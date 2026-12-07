import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wm.data import TokenDataset, to_uint8
from wm.dynamics import DynamicsModel
from wm.train_utils import MetricLogger, load_checkpoint, lr_at, make_optimizer, psnr, save_checkpoint, set_lr


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tokens")
    p.add_argument("--root", default=".")
    p.add_argument("--run", default="dynamics")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--context-noise", type=float, default=0.0)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--sample-steps", type=int, default=8)
    p.add_argument("--tokenizer", default="")
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def build_model(cfg, meta):
    return DynamicsModel(
        vocab_size=meta["vocab_size"], num_actions=meta["num_actions"], num_patches=meta["num_patches"],
        dim=cfg["dim"], depth=cfg["depth"], heads=cfg["heads"], max_frames=cfg["frames"],
        grad_checkpoint=cfg.get("grad_checkpoint", False),
    )


def masked_loss(model, tokens, actions, generator=None, context_noise=0.0, forward=None):
    inputs, mask = model.random_mask(tokens, generator)
    inputs = torch.where(mask, inputs, model.corrupt_context(tokens, context_noise, generator))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = (forward if forward is not None else model)(inputs, actions)
    picked = logits[mask].float()
    target = tokens[mask]
    loss = F.cross_entropy(picked, target)
    acc = (picked.argmax(-1) == target).float().mean()
    return loss, acc, mask.float().mean()


def load_tokenizer(path, device):
    from train.train_tokenizer import build_model as build_tokenizer
    cfg = torch.load(path, map_location="cpu", weights_only=False)["config"]
    tok = build_tokenizer(cfg).to(device)
    load_checkpoint(path, tok, device=device)
    return tok.eval()


def load_dynamics(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(state["config"], state["meta"]).to(device)
    load_checkpoint(path, model, device=device)
    return model.eval(), state["config"], state["meta"]


@torch.no_grad()
def decode_frames(tok, idx):
    B, T, N = idx.shape
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = tok.decode_indices(idx.reshape(B * T, 1, N))
    return x.view(B, T, *x.shape[2:]).float()


@torch.no_grad()
def evaluate(model, batches, steps, tok=None, seed=0):
    model.eval()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    losses, accs = [], []
    for tokens, actions, _ in batches:
        loss, acc, _ = masked_loss(model, tokens, actions, gen)
        losses.append(loss.item())
        accs.append(acc.item())

    tokens, actions, _ = batches[0]
    ctx, acts, target = tokens[:, :-1], actions, tokens[:, -1]
    rand_acts = acts.clone()
    rand_acts[:, -1] = torch.randint(0, model.num_actions, (acts.shape[0],), device=acts.device, generator=gen)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model.sample_next_frame(ctx, acts, steps, temperature=0.0)
        pred_rand = model.sample_next_frame(ctx, rand_acts, steps, temperature=0.0)
    out = dict(loss=float(np.mean(losses)), acc=float(np.mean(accs)),
               next_acc=(pred == target).float().mean().item(),
               next_acc_random=(pred_rand == target).float().mean().item())

    if tok is not None:
        frames = decode_frames(tok, torch.stack([ctx[:, -1], target, pred, pred_rand], dim=1))
        out["psnr"] = psnr(F.mse_loss(frames[:, 2], frames[:, 1]).item())
        out["psnr_random"] = psnr(F.mse_loss(frames[:, 3], frames[:, 1]).item())
        out["delta_psnr"] = out["psnr"] - out["psnr_random"]
        out["frames"] = frames
    model.train()
    return out


def save_strip(path, frames, clips=4):
    f = to_uint8(frames[:clips]).cpu().numpy()
    grid = np.concatenate([np.concatenate(list(f[c]), 1) for c in range(len(f))], 0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(path)


def main(args, on_save=None):
    cfg = vars(args)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    meta = json.load(open(os.path.join(args.data, "meta.json")))

    ckpt_path = f"{args.root}/checkpoints/{args.run}/last.pt"
    out_dir = f"{args.root}/outputs/{args.run}"
    logger = MetricLogger(f"{args.root}/logs/{args.run}.jsonl")

    train_set = TokenDataset(args.data, args.frames, "train", device=device)
    val_set = TokenDataset(args.data, args.frames, "val", device=device)
    val_batches = val_set.fixed_batches(args.batch, args.eval_batches)
    tok = load_tokenizer(args.tokenizer, device) if args.tokenizer else None

    model = build_model(cfg, meta).to(device)
    opt = make_optimizer(model, args.lr, args.weight_decay)
    print(f"dynamics params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | train clips {len(train_set)} | val clips {len(val_set)}", flush=True)

    start = 0
    if args.resume and os.path.exists(ckpt_path):
        start = load_checkpoint(ckpt_path, model, opt, device)["step"] + 1
        print(f"resumed from step {start}", flush=True)

    step_model = torch.compile(model) if args.compile else model
    gen = torch.Generator(device=device).manual_seed(args.seed + start)
    fixed = train_set.sample(args.batch, gen) if args.overfit else None

    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_last = time.time()
    for step in range(start, args.steps):
        tokens, actions, _ = fixed if args.overfit else train_set.sample(args.batch, gen)
        lr = lr_at(step, args.lr, args.warmup, args.steps)
        set_lr(opt, lr)

        loss, acc, mask_frac = masked_loss(model, tokens, actions, gen, args.context_noise, step_model)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()
        opt.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            torch.cuda.synchronize()
            dt = (time.time() - t_last) / (args.log_every if step > start else 1)
            t_last = time.time()
            logger.log(step, split="train", loss=loss.item(), acc=acc.item(), mask_frac=mask_frac.item(),
                       grad_norm=grad_norm, lr=lr, step_s=dt, mem_gb=torch.cuda.max_memory_allocated() / 2**30)

        if (step % args.eval_every == 0 and step > start) or step == args.steps - 1:
            ev = evaluate(model, [fixed] if args.overfit else val_batches, args.sample_steps, tok)
            frames = ev.pop("frames", None)
            logger.log(step, split="val", **ev)
            if frames is not None:
                save_strip(f"{out_dir}/next_{step:07d}.png", frames)

        if (step % args.save_every == 0 and step > start) or step == args.steps - 1:
            save_checkpoint(ckpt_path, model, opt, step, cfg, extra={"meta": meta})
            if on_save:
                on_save()


if __name__ == "__main__":
    main(parse_args())
