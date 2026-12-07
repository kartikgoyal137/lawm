import json
import math
import os
import time

import torch


def make_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "pos_" not in name and "codebook" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=torch.cuda.is_available())


def lr_at(step, max_lr, warmup, total, min_ratio=0.1):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def psnr(mse_pm1):
    return 10 * math.log10(4.0 / max(mse_pm1, 1e-12))


def code_perplexity(indices, num_codes):
    probs = torch.bincount(indices.reshape(-1), minlength=num_codes).float()
    probs = probs / probs.sum()
    return torch.exp(-(probs * torch.log(probs + 1e-10)).sum()).item()


def save_checkpoint(path, model, opt, step, config, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = getattr(model, "_orig_mod", model)
    state = {"model": raw.state_dict(), "opt": opt.state_dict() if opt else None, "step": step, "config": config}
    if extra:
        state.update(extra)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, opt=None, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    getattr(model, "_orig_mod", model).load_state_dict(state["model"])
    if opt is not None and state.get("opt") is not None:
        opt.load_state_dict(state["opt"])
    return state


class MetricLogger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.file = open(path, "a")
        self.t0 = time.time()

    def log(self, step, **metrics):
        record = {"step": step, "time": round(time.time() - self.t0, 1), **metrics}
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()
        parts = [f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in record.items()]
        print(" | ".join(parts), flush=True)
