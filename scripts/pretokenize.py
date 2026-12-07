import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from train.train_lam import build_model as build_lam
from train.train_tokenizer import build_model as build_tokenizer
from wm.data import to_float
from wm.train_utils import load_checkpoint, psnr


def load(path, builder, device):
    cfg = torch.load(path, map_location="cpu", weights_only=False)["config"]
    model = builder(cfg).to(device)
    load_checkpoint(path, model, device=device)
    return model.eval(), cfg


@torch.no_grad()
def encode_tokens(tok, x):
    B, T = x.shape[:2]
    _, idx = tok.encode(x.reshape(B * T, 1, *x.shape[2:]))
    return idx.view(B, T, -1)


@torch.no_grad()
def encode_actions(lam, x, window):
    B, T = x.shape[:2]
    out = torch.empty(B, T - 1, dtype=torch.long, device=x.device)
    w = min(window, T)
    _, idx, _, _ = lam.encode_actions(x[:, :w])
    out[:, :w - 1] = idx
    for t in range(w - 1, T - 1):
        _, idx, _, _ = lam.encode_actions(x[:, t + 2 - w:t + 2])
        out[:, t] = idx[:, -1]
    return out


@torch.no_grad()
def check_quality(tok, x):
    B, T = x.shape[:2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        per_frame = tok.decode_indices(encode_tokens(tok, x).view(B * T, 1, -1)).view_as(x)
        W = tok.encoder.pos_t.shape[1]
        windowed = torch.cat([tok(x[:, s:s + W])[0] for s in range(0, T, W)], dim=1)
    mse = lambda a: torch.mean((a.float() - x) ** 2).item()
    print(f"tokenizer PSNR: per-frame {psnr(mse(per_frame)):.2f} dB | {W}-frame windows {psnr(mse(windowed)):.2f} dB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/coinrun")
    p.add_argument("--out", default="data/tokens")
    p.add_argument("--tokenizer", default="checkpoints/tokenizer/last.pt")
    p.add_argument("--lam", default="checkpoints/lam/last.pt")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-shards", type=int, default=0)
    p.add_argument("--lam-window", type=int, default=2)
    p.add_argument("--latent-only", action="store_true")
    args = p.parse_args()

    device = "cuda"
    tok, tok_cfg = (None, None) if args.latent_only else load(args.tokenizer, build_tokenizer, device)
    lam, lam_cfg = load(args.lam, build_lam, device)
    os.makedirs(args.out, exist_ok=True)

    frame_files = sorted(glob.glob(os.path.join(args.data, "frames_*.npy")))
    action_files = sorted(glob.glob(os.path.join(args.data, "actions_*.npy")))
    if args.max_shards:
        frame_files, action_files = frame_files[:args.max_shards], action_files[:args.max_shards]

    t0 = time.time()
    for i, (ff, af) in enumerate(zip(frame_files, action_files)):
        frames = np.load(ff, mmap_mode="r")
        S, T = frames.shape[:2]
        name = os.path.basename(ff).replace("frames_", "")
        tokens = None if args.latent_only else np.empty((S, T, tok.num_patches), dtype=np.uint16)
        latent = np.empty((S, T - 1), dtype=np.uint8)
        for c0 in range(0, S, args.batch):
            x = to_float(torch.from_numpy(np.ascontiguousarray(frames[c0:c0 + args.batch])), device)
            if i == 0 and c0 == 0 and tok is not None:
                check_quality(tok, x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if tokens is not None:
                    tokens[c0:c0 + len(x)] = encode_tokens(tok, x).cpu().numpy().astype(np.uint16)
                latent[c0:c0 + len(x)] = encode_actions(lam, x, args.lam_window).cpu().numpy().astype(np.uint8)
        if tokens is not None:
            np.save(os.path.join(args.out, f"tokens_{name}"), tokens)
            np.save(os.path.join(args.out, f"actions_{name}"), np.load(af))
        np.save(os.path.join(args.out, f"latent_{name}"), latent)
        usage = np.bincount(latent.ravel(), minlength=lam.num_actions) / latent.size
        codes = "" if tokens is None else f" | codes used {len(np.unique(tokens))}"
        print(f"shard {i + 1}/{len(frame_files)} | {time.time() - t0:.0f}s{codes} | action usage {np.round(usage, 3).tolist()}", flush=True)

    meta_path = os.path.join(args.out, "meta.json")
    meta = json.load(open(meta_path)) if args.latent_only else json.load(open(os.path.join(args.data, "meta.json")))
    if not args.latent_only:
        meta.update(vocab_size=tok.vocab_size, num_patches=tok.num_patches, tokenizer_ckpt=args.tokenizer, tokenizer_config=tok_cfg)
    meta.update(num_actions=lam.num_actions, lam_ckpt=args.lam, lam_config=lam_cfg, lam_window=args.lam_window)
    json.dump(meta, open(meta_path, "w"), indent=2)


if __name__ == "__main__":
    main()
