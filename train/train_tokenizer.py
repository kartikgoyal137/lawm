import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wm.data import ClipDataset, Prefetcher, to_float, to_uint8
from wm.tokenizer import VideoTokenizer
from wm.train_utils import (MetricLogger, code_perplexity, load_checkpoint, lr_at, make_optimizer, psnr,
                            save_checkpoint, set_lr)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/coinrun")
    p.add_argument("--run", default="tokenizer")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--enc-depth", type=int, default=6)
    p.add_argument("--dec-depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_model(cfg):
    return VideoTokenizer(
        patch=cfg["patch"], dim=cfg["dim"], enc_depth=cfg["enc_depth"], dec_depth=cfg["dec_depth"],
        heads=cfg["heads"], max_frames=cfg["frames"], grad_checkpoint=cfg.get("grad_checkpoint", False),
    )


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    mses, all_idx = [], []
    for frames, _ in batches:
        x = to_float(frames, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            recon, idx = model(x)
        mses.append(F.mse_loss(recon.float(), x).item())
        all_idx.append(idx)
    model.train()
    return float(np.mean(mses)), torch.cat([i.reshape(-1) for i in all_idx]), x, recon


def save_grid(path, x, recon, clips=4):
    x, recon = to_uint8(x[:clips]).cpu().numpy(), to_uint8(recon[:clips]).cpu().numpy()
    T = x.shape[1]
    ts = sorted({0, T // 2, T - 1})
    rows = [np.concatenate([np.concatenate([x[c, t], recon[c, t]], 1) for t in ts], 1) for c in range(len(x))]
    grid = np.concatenate(rows, 0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(path)


def main():
    args = parse_args()
    cfg = vars(args)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"

    ckpt_path = f"checkpoints/{args.run}/last.pt"
    out_dir = f"outputs/{args.run}"
    logger = MetricLogger(f"logs/{args.run}.jsonl")

    train_set = ClipDataset(args.data, args.frames, "train")
    val_set = ClipDataset(args.data, args.frames, "val")
    val_batches = val_set.fixed_batches(args.batch, args.eval_batches)

    model = build_model(cfg).to(device)
    opt = make_optimizer(model, args.lr, args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"tokenizer params {n_params / 1e6:.1f}M | train clips {len(train_set)} | val clips {len(val_set)}")

    start = 0
    if args.resume and os.path.exists(ckpt_path):
        start = load_checkpoint(ckpt_path, model, opt, device)["step"] + 1
        print(f"resumed from step {start}")

    step_fn = torch.compile(model) if args.compile else model
    loader = None if args.overfit else Prefetcher(train_set, args.batch, args.seed + start)
    fixed = train_set.sample(args.batch, np.random.default_rng(args.seed)) if args.overfit else None

    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_last = time.time()
    for step in range(start, args.steps):
        frames, _ = fixed if args.overfit else loader.next()
        x = to_float(frames, device)
        lr = lr_at(step, args.lr, args.warmup, args.steps)
        set_lr(opt, lr)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            recon, idx = step_fn(x)
        loss = F.mse_loss(recon.float(), x)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()
        opt.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            torch.cuda.synchronize()
            dt = (time.time() - t_last) / (args.log_every if step > start else 1)
            t_last = time.time()
            l = loss.item()
            logger.log(step, split="train", loss=l, psnr=psnr(l), ppl=code_perplexity(idx, model.vocab_size),
                       grad_norm=grad_norm, lr=lr, step_s=dt, mem_gb=torch.cuda.max_memory_allocated() / 2**30)

        if (step % args.eval_every == 0 and step > start) or step == args.steps - 1:
            if not args.overfit:
                mse, val_idx, vx, vrecon = evaluate(model, val_batches, device)
                logger.log(step, split="val", loss=mse, psnr=psnr(mse), ppl=code_perplexity(val_idx, model.vocab_size),
                           codes_used=int(torch.unique(val_idx).numel()))
                save_grid(f"{out_dir}/val_{step:07d}.png", vx, vrecon)
            else:
                save_grid(f"{out_dir}/overfit_{step:07d}.png", x, recon)

        if (step % args.save_every == 0 and step > start) or step == args.steps - 1:
            save_checkpoint(ckpt_path, model, opt, step, cfg)


if __name__ == "__main__":
    main()
