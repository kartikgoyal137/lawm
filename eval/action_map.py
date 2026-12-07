import argparse
import glob
import json
import os

import numpy as np

from wm.metrics import confusion, mutual_information

KEY_ACTIONS = ["NOOP", "LEFT", "RIGHT", "UP", "LEFT+UP", "RIGHT+UP"]


def score_matrix(counts):
    p_ua = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    p_a = counts.sum(0) / counts.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.where(p_ua > 0, np.log(p_ua / np.maximum(p_a[None], 1e-12)), 0.0)
    return p_ua * pmi


def build_map(counts, names, keys=KEY_ACTIONS):
    scores = score_matrix(counts)
    mapping, details = {}, {}
    for key in keys:
        u = names.index(key)
        order = np.argsort(-scores[u])
        mapping[key] = int(order[0])
        details[key] = [(int(a), float(scores[u, a])) for a in order[:3]]
    return mapping, details


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="data/tokens")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.tokens, "meta.json")))
    names, num_actions = meta["action_names"], meta["num_actions"]
    real = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(args.tokens, "actions_*.npy")))])
    latent = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(args.tokens, "latent_*.npy")))])
    counts = confusion(real, latent, len(names), num_actions)
    mi, nmi, _, _ = mutual_information(counts)

    mapping, details = build_map(counts, names)
    print(f"transitions {counts.sum()} | MI {mi:.3f} bits | NMI {nmi:.3f}")
    for key, top in details.items():
        print(f"  {key:<9} -> code {mapping[key]}   candidates " + ", ".join(f"{a}:{s:.3f}" for a, s in top))
    out = args.out or os.path.join(args.tokens, "action_map.json")
    json.dump({"map": mapping, "mi_bits": mi, "nmi": nmi, "counts": counts.tolist()}, open(out, "w"), indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
