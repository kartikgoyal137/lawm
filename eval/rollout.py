import argparse
import os

import numpy as np
import torch
from PIL import Image

from train.train_dynamics import decode_frames, load_dynamics, load_tokenizer
from wm.data import TokenDataset, to_uint8
from wm.train_utils import psnr


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dynamics", default="checkpoints/dynamics/last.pt")
    p.add_argument("--tokenizer", default="checkpoints/tokenizer/last.pt")
    p.add_argument("--tokens", default="data/tokens")
    p.add_argument("--context", type=int, default=4)
    p.add_argument("--clips", type=int, default=64)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--gif", default="outputs/rollout.gif")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda"
    dyn, cfg, meta = load_dynamics(args.dynamics, device)
    tok = load_tokenizer(args.tokenizer, device)
    val = TokenDataset(args.tokens, cfg["frames"], "val", device=device)
    tokens, actions, _ = val.fixed_batches(args.clips, 1)[0]
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rand_actions = torch.randint(0, dyn.num_actions, actions.shape, device=device, generator=gen)
    rand_actions[:, :args.context - 1] = actions[:, :args.context - 1]

    ctx = tokens[:, :args.context]
    preds, preds_rand = [], []
    for c in range(0, len(tokens), args.chunk):
        sl = slice(c, c + args.chunk)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds.append(dyn.rollout(ctx[sl], actions[sl], args.steps, args.temperature, generator=gen))
            preds_rand.append(dyn.rollout(ctx[sl], rand_actions[sl], args.steps, args.temperature, generator=gen))
    pred, pred_rand = torch.cat(preds), torch.cat(preds_rand)

    truth = decode_frames(tok, tokens)
    imagined = decode_frames(tok, pred)
    imagined_rand = decode_frames(tok, pred_rand)

    T = tokens.shape[1]
    print(f"context {args.context} frames | horizon {T - args.context} | clips {len(tokens)} | MaskGIT steps {args.steps} | temperature {args.temperature}")
    print(f"{'h':>3} {'PSNR':>7} {'random':>7} {'delta':>7} {'token acc':>10}")
    for t in range(args.context, T):
        a = psnr(torch.mean((imagined[:, t] - truth[:, t]) ** 2).item())
        b = psnr(torch.mean((imagined_rand[:, t] - truth[:, t]) ** 2).item())
        acc = (pred[:, t] == tokens[:, t]).float().mean().item()
        print(f"{t - args.context + 1:>3} {a:7.2f} {b:7.2f} {a - b:7.2f} {acc:10.1%}")

    clips = 4
    rows = [torch.cat([truth[c], imagined[c], imagined_rand[c]], dim=2) for c in range(clips)]
    video = to_uint8(torch.cat(rows, dim=1)).cpu().numpy()
    os.makedirs(os.path.dirname(args.gif) or ".", exist_ok=True)
    imgs = [Image.fromarray(f).resize((f.shape[1] * 3, f.shape[0] * 3), Image.NEAREST) for f in video]
    imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=150, loop=0)
    print(f"wrote {args.gif}  (columns: truth | imagined with inferred actions | imagined with random actions)")


if __name__ == "__main__":
    main()
