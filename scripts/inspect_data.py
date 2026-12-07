import argparse
import glob
import json
import os

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/coinrun")
    p.add_argument("--clips", type=int, default=8)
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--out", default="outputs/data_preview.gif")
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.data, "meta.json")))
    names = meta["action_names"]
    frame_files = sorted(glob.glob(os.path.join(args.data, "frames_*.npy")))
    action_files = sorted(glob.glob(os.path.join(args.data, "actions_*.npy")))

    frames = np.load(frame_files[0], mmap_mode="r")
    print(f"shards: {len(frame_files)} | shard0 frames {frames.shape} {frames.dtype}")

    acts = np.concatenate([np.load(f) for f in action_files]).ravel()
    counts = np.bincount(acts, minlength=len(names))
    print("\naction histogram:")
    for k, c in enumerate(counts):
        if c:
            print(f"  {k:2d} {names[k]:<11} {c / counts.sum():6.1%}")

    sample = frames[: min(256, len(frames))].astype(np.float32)
    diff = np.abs(sample[:, 1:] - sample[:, :-1]).mean()
    print(f"\nmean |x_(t+1) - x_t| over pixels: {diff:.2f} (out of 255)")

    clips = np.asarray(frames[: args.clips])
    K, T, H, W, C = clips.shape
    tiled = clips.transpose(1, 2, 0, 3, 4).reshape(T, H, K * W, C)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    imgs = [Image.fromarray(f).resize((K * W * args.scale, H * args.scale), Image.NEAREST) for f in tiled]
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=120, loop=0)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
