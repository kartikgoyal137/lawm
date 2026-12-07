import argparse
import glob
import json
import os

import numpy as np

from wm.metrics import confusion, mutual_information
from wm.motion import KEY_MOTION, MOTION_NAMES, motion_class, scene_shift

KEY_ACTIONS = ["NOOP", "LEFT", "RIGHT", "UP", "LEFT+UP", "RIGHT+UP"]


def score_matrix(counts):
    p_ua = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    p_a = counts.sum(0) / counts.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.where(p_ua > 0, np.log(p_ua / np.maximum(p_a[None], 1e-12)), 0.0)
    return p_ua * pmi


def build_map(counts, names, keys=KEY_ACTIONS, targets=None):
    scores = score_matrix(counts)
    mapping, details = {}, {}
    for key in keys:
        u = names.index(targets[key] if targets else key)
        order = np.argsort(-scores[u])
        mapping[key] = int(order[0])
        details[key] = [(int(a), float(scores[u, a])) for a in order[:3]]
    return mapping, details


def motion_counts(tokens_dir, frames_dir, num_actions, max_shards=0):
    counts = np.zeros((len(MOTION_NAMES), num_actions), dtype=np.int64)
    used = 0
    for lf in sorted(glob.glob(os.path.join(tokens_dir, "latent_*.npy"))):
        ff = os.path.join(frames_dir, os.path.basename(lf).replace("latent_", "frames_"))
        if not os.path.exists(ff):
            continue
        motion = motion_class(scene_shift(np.load(ff, mmap_mode="r")))
        counts += confusion(motion, np.load(lf), len(MOTION_NAMES), num_actions)
        used += 1
        if max_shards and used >= max_shards:
            break
    assert used, f"no frames_*.npy in {frames_dir} matching latent_*.npy in {tokens_dir}"
    return counts, used


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="data/tokens")
    p.add_argument("--frames", default=None)
    p.add_argument("--max-shards", type=int, default=4)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.tokens, "meta.json")))
    num_actions = meta["num_actions"]
    if args.frames:
        counts, used = motion_counts(args.tokens, args.frames, num_actions, args.max_shards)
        mapping, details = build_map(counts, MOTION_NAMES, targets=KEY_MOTION)
        source = f"visible motion ({used} shards)"
    else:
        names = meta["action_names"]
        real = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(args.tokens, "actions_*.npy")))])
        latent = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(args.tokens, "latent_*.npy")))])
        counts = confusion(real, latent, len(names), num_actions)
        mapping, details = build_map(counts, names)
        source = "real buttons"
    mi, nmi, _, _ = mutual_information(counts)

    print(f"mapping from {source} | transitions {counts.sum()} | MI {mi:.3f} bits | NMI {nmi:.3f}")
    for key, top in details.items():
        print(f"  {key:<9} -> code {mapping[key]}   candidates " + ", ".join(f"{a}:{s:.3f}" for a, s in top))
    out = args.out or os.path.join(args.tokens, "action_map.json")
    json.dump({"map": mapping, "source": source, "mi_bits": mi, "nmi": nmi, "counts": counts.tolist()}, open(out, "w"), indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
