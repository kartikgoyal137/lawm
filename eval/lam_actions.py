import argparse
import json

import numpy as np
import torch

from train.train_lam import NUM_REAL_ACTIONS, build_model
from wm.data import ClipDataset, to_float
from wm.metrics import confusion, mutual_information
from wm.motion import MOTION_NAMES, motion_class, scene_shift
from wm.train_utils import load_checkpoint


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/lam/last.pt")
    p.add_argument("--data", default="data/coinrun")
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = "cuda"
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = build_model(cfg).to(device)
    load_checkpoint(args.ckpt, model, device=device)
    model.eval()

    names = json.load(open(f"{args.data}/meta.json"))["action_names"]
    val = ClipDataset(args.data, cfg["frames"], "val")
    W, L = val.window, val.clip_len
    reals, lats, motions = [], [], []
    for start in range(0, L - W + 1, W - 1):
        for c0 in range(0, val.sizes[0], args.batch):
            items = [val.get(0, c, start) for c in range(c0, min(c0 + args.batch, val.sizes[0]))]
            x = to_float(torch.from_numpy(np.stack([f for f, _ in items])), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, idx, _, _ = model.encode_actions(x)
            reals.append(np.stack([a for _, a in items]))
            lats.append(idx.cpu().numpy())
            motions.append(motion_class(scene_shift(np.stack([f for f, _ in items]))))

    counts = confusion(np.concatenate(reals), np.concatenate(lats), NUM_REAL_ACTIONS, model.num_actions)
    mi, nmi, h_real, h_lat = mutual_information(counts)
    used = [r for r in range(NUM_REAL_ACTIONS) if counts[r].sum() > 0]

    print(f"transitions {counts.sum()} | MI {mi:.3f} bits | NMI {nmi:.3f} | H(real) {h_real:.3f} | H(latent) {h_lat:.3f} (max {np.log2(model.num_actions):.0f})")
    print("\nP(real action | latent code), columns = latent codes")
    print(f"{'':<12}" + "".join(f"{a:>7d}" for a in range(model.num_actions)))
    col = counts / np.maximum(counts.sum(0, keepdims=True), 1)
    for r in used:
        print(f"{names[r]:<12}" + "".join(f"{v:7.2f}" for v in col[r]))
    print(f"{'usage':<12}" + "".join(f"{v:7.1%}" for v in counts.sum(0) / counts.sum()))
    print("\nmost likely real action per latent code:")
    for a in range(model.num_actions):
        if counts[:, a].sum():
            top = np.argsort(-col[:, a])[:2]
            print(f"  code {a}: {names[top[0]]} ({col[top[0], a]:.0%}), then {names[top[1]]} ({col[top[1], a]:.0%})")
    m_counts = confusion(np.concatenate(motions), np.concatenate(lats), len(MOTION_NAMES), model.num_actions)
    m_mi, m_nmi, _, _ = mutual_information(m_counts)
    b_mi, _, _, _ = mutual_information(confusion(np.concatenate(motions), np.concatenate(reals), len(MOTION_NAMES), NUM_REAL_ACTIONS))
    print(f"\nvisible motion: MI(latent; motion) {m_mi:.3f} bits | NMI {m_nmi:.3f} | ceiling check MI(button; motion) {b_mi:.3f} bits")
    print("P(motion | latent code), columns = latent codes")
    m_col = m_counts / np.maximum(m_counts.sum(0, keepdims=True), 1)
    for r in range(len(MOTION_NAMES)):
        print(f"{MOTION_NAMES[r]:<12}" + "".join(f"{v:7.2f}" for v in m_col[r]))
    if args.out:
        np.save(args.out, counts)


if __name__ == "__main__":
    main()
