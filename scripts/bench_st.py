import argparse
import time

import torch

from wm.st_transformer import STTransformer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--patches", type=int, default=256)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    model = STTransformer(args.dim, args.depth, args.heads, args.frames, args.patches).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    step = torch.compile(model) if args.compile else model
    x = torch.randn(args.batch, args.frames, args.patches, args.dim, device=dev)

    torch.cuda.reset_peak_memory_stats()
    for i in range(args.steps + 2):
        if i == 2:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = step(x).float().pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args.steps

    print(f"gpu {torch.cuda.get_device_name(0)}")
    print(f"params {n_params / 1e6:.1f}M | B={args.batch} T={args.frames} N={args.patches} D={args.dim} depth={args.depth}")
    print(f"train step {dt * 1000:.0f} ms | {args.batch / dt:.1f} clips/s | peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
