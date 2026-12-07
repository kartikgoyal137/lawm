import numpy as np
import torch

MOTION_NAMES = [f"{h}{v}" for h in ("left", "still", "right") for v in ("+up", "", "+down")]
KEY_MOTION = {"NOOP": "still", "LEFT": "left", "RIGHT": "right", "UP": "still+up", "LEFT+UP": "left+up", "RIGHT+UP": "right+up"}


@torch.no_grad()
def scene_shift(frames, radius=3, chunk=256):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    crop = slice(radius, frames.shape[2] - radius)
    shifts = [(dx, dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
    out = []
    for c0 in range(0, frames.shape[0], chunk):
        part = frames[c0:c0 + chunk]
        xc = (part if torch.is_tensor(part) else torch.from_numpy(np.array(part))).to(device).float()
        a, b = xc[:, :-1], xc[:, 1:]
        errs = torch.stack([
            (a[:, :, crop, crop] - torch.roll(b, shifts=(dy, dx), dims=(2, 3))[:, :, crop, crop]).abs().mean((2, 3, 4))
            for dx, dy in shifts
        ], dim=-1)
        out.append(torch.tensor(shifts, device=device)[errs.argmin(-1)].cpu())
    return torch.cat(out).numpy()


def motion_class(shift):
    sx, sy = np.sign(shift[..., 0]), np.sign(shift[..., 1])
    return ((sx + 1) * 3 + (sy + 1)).astype(np.int64)
