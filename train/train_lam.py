import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wm.data import ClipDataset, Prefetcher, to_float, to_uint8
from wm.lam import LatentActionModel
from wm.metrics import confusion, mutual_information
from wm.train_utils import MetricLogger, load_checkpoint, lr_at, make_optimizer, psnr, save_checkpoint, set_lr

NUM_REAL_ACTIONS = 15


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/coinrun")
    p.add_argument("--run", default="lam")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--enc-depth", type=int, default=4)
    p.add_argument("--dec-depth", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patch", type=int, default=8)
    p.add_argument("--num-actions", type=int, default=8)
    p.add_argument("--action-dim", type=int, default=32)
    p.add_argument("--beta", type=float, default=0.25)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_model(cfg):
    return LatentActionModel(
        patch=cfg["patch"], dim=cfg["dim"], enc_depth=cfg["enc_depth"], dec_depth=cfg["dec_depth"],
        heads=cfg["heads"], max_frames=cfg["frames"], num_actions=cfg["num_actions"],
        action_dim=cfg["action_dim"], beta=cfg["beta"], grad_checkpoint=cfg.get("grad_checkpoint", False),
    )


@torch.no_grad()
def evaluate(model, batches, device, seed=0):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    mse_inf, mse_rand, mse_copy, reals, lats = [], [], [], [], []
    for frames, actions in batches:
        x = to_float(frames, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            recon, idx, _, _ = model(x)
            rand_idx = torch.randint(0, model.num_actions, idx.shape, device=device, generator=gen)
            recon_rand = model.decode_indices(x[:, :-1], rand_idx)
        target = x[:, 1:]
        mse_inf.append(F.mse_loss(recon.float(), target).item())
        mse_rand.append(F.mse_loss(recon_rand.float(), target).item())
        mse_copy.append(F.mse_loss(x[:, :-1], target).item())
        reals.append(actions.numpy())
        lats.append(idx.cpu().numpy())
    model.train()
    counts = confusion(np.concatenate(reals), np.concatenate(lats), NUM_REAL_ACTIONS, model.num_actions)
    return dict(
        psnr=psnr(np.mean(mse_inf)), psnr_random=psnr(np.mean(mse_rand)), psnr_copy=psnr(np.mean(mse_copy)),
        counts=counts, x=x, recon=recon,
    )


@torch.no_grad()
def action_grid(model, x, clip=0, t=None):
    model.eval()
    T = x.shape[1]
    t = min(T // 2, T - 2) if t is None else t
    past = x[clip:clip + 1, :t + 1].expand(model.num_actions, -1, -1, -1, -1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z, idx, _, _ = model.encode_actions(x[clip:clip + 1, :t + 2])
        indices = idx.expand(model.num_actions, -1).clone()
        indices[:, t] = torch.arange(model.num_actions, device=x.device)
        preds = model.decode_indices(past, indices)[:, t]
    model.train()
    return to_uint8(x[clip, t]).cpu().numpy(), to_uint8(x[clip, t + 1]).cpu().numpy(), to_uint8(preds).cpu().numpy(), int(idx[0, t])


def save_images(out_dir, step, model, ev):
    x, recon = ev["x"], ev["recon"]
    T = x.shape[1]
    t = T // 2
    xs, ys, rs = to_uint8(x[:4, t - 1]).cpu().numpy(), to_uint8(x[:4, t]).cpu().numpy(), to_uint8(recon[:4, t - 1]).cpu().numpy()
    rows = [np.concatenate([xs[i], ys[i], rs[i]], 1) for i in range(len(xs))]
    pred_grid = np.concatenate(rows, 0)

    cur, nxt, preds, chosen = action_grid(model, x)
    gap = np.full((64, 4, 3), 255, np.uint8)
    act_row = np.concatenate([cur, gap, nxt, gap] + sum([[p, gap] for p in preds], [])[:-1], 1)

    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(pred_grid).resize((pred_grid.shape[1] * 3, pred_grid.shape[0] * 3), Image.NEAREST).save(f"{out_dir}/pred_{step:07d}.png")
    Image.fromarray(act_row).resize((act_row.shape[1] * 3, act_row.shape[0] * 3), Image.NEAREST).save(f"{out_dir}/actions_{step:07d}.png")
    return chosen


def main():
    args = parse_args()
    cfg = vars(args)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"

    ckpt_path = f"checkpoints/{args.run}/last.pt"
    out_dir = f"outputs/{args.run}"
    logger = MetricLogger(f"logs/{args.run}.jsonl")

    train_set = ClipDataset(args.data, args.frames, "train")
    val_set = ClipDataset(args.data, args.frames, "val")
    val_batches = val_set.fixed_batches(args.batch, args.eval_batches)

    model = build_model(cfg).to(device)
    opt = make_optimizer(model, args.lr, args.weight_decay)
    print(f"lam params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | train clips {len(train_set)} | val clips {len(val_set)}")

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
            recon, idx, vq_loss, ppl = step_fn(x)
        rec_loss = F.mse_loss(recon.float(), x[:, 1:])
        loss = rec_loss + vq_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()
        opt.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            torch.cuda.synchronize()
            dt = (time.time() - t_last) / (args.log_every if step > start else 1)
            t_last = time.time()
            r = rec_loss.item()
            logger.log(step, split="train", rec=r, psnr=psnr(r), vq=vq_loss.item(), ppl=ppl.item(),
                       grad_norm=grad_norm, lr=lr, step_s=dt, mem_gb=torch.cuda.max_memory_allocated() / 2**30)

        if (step % args.eval_every == 0 and step > start) or step == args.steps - 1:
            batches = [fixed] if args.overfit else val_batches
            ev = evaluate(model, batches, device)
            mi, nmi, h_real, h_lat = mutual_information(ev["counts"])
            save_images(out_dir, step, model, ev)
            logger.log(step, split="val", psnr=ev["psnr"], psnr_random=ev["psnr_random"], psnr_copy=ev["psnr_copy"],
                       delta_psnr=ev["psnr"] - ev["psnr_random"], mi_bits=mi, nmi=nmi, h_real=h_real, h_latent=h_lat,
                       usage=ev["counts"].sum(0).tolist())

        if (step % args.save_every == 0 and step > start) or step == args.steps - 1:
            save_checkpoint(ckpt_path, model, opt, step, cfg)


if __name__ == "__main__":
    main()
