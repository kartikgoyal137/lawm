import torch
import torch.nn as nn
import torch.nn.functional as F


class FSQ(nn.Module):
    def __init__(self, levels=(8, 5, 5, 5), eps=1e-3):
        super().__init__()
        levels = torch.tensor(levels, dtype=torch.int64)
        self.register_buffer("levels", levels, persistent=False)
        self.register_buffer("half_width", (levels // 2).float(), persistent=False)
        basis = torch.cumprod(torch.cat([torch.ones(1, dtype=torch.int64), levels[:-1]]), dim=0)
        self.register_buffer("basis", basis, persistent=False)
        self.dim = len(levels)
        self.num_codes = int(levels.prod())
        self.eps = eps

    def bound(self, z):
        half_l = (self.levels.float() - 1) * (1 - self.eps) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def forward(self, z):
        z = z.float()
        bounded = self.bound(z)
        rounded = bounded + (torch.round(bounded) - bounded).detach()
        indices = self.codes_to_indices(rounded)
        return rounded / self.half_width, indices

    def codes_to_indices(self, rounded):
        digits = (rounded + self.half_width).round().long()
        return (digits * self.basis).sum(dim=-1)

    def indices_to_codes(self, indices):
        digits = (indices.unsqueeze(-1) // self.basis) % self.levels
        return (digits.float() - self.half_width) / self.half_width


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes, dim, beta=0.25, usage_decay=0.99, reset_frac=0.1):
        super().__init__()
        self.num_codes = num_codes
        self.dim = dim
        self.beta = beta
        self.usage_decay = usage_decay
        self.reset_frac = reset_frac
        self.codebook = nn.Parameter(torch.randn(num_codes, dim) * dim ** -0.5)
        self.register_buffer("usage", torch.full((num_codes,), 1.0 / num_codes))

    def nearest(self, flat):
        cb = self.codebook.float()
        dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ cb.t() + cb.pow(2).sum(1)[None]
        return dist.argmin(dim=1)

    def forward(self, z):
        shape = z.shape
        flat = z.float().reshape(-1, self.dim)
        indices = self.nearest(flat)
        codes = self.codebook[indices].float()

        codebook_loss = F.mse_loss(codes, flat.detach())
        commit_loss = F.mse_loss(flat, codes.detach())
        vq_loss = codebook_loss + self.beta * commit_loss

        z_q = flat + (codes - flat).detach()

        probs = torch.bincount(indices, minlength=self.num_codes).float() / indices.numel()
        perplexity = torch.exp(-(probs * torch.log(probs + 1e-10)).sum())

        if self.training:
            self.reset_dead_codes(flat.detach(), probs)

        return z_q.view(shape), indices.view(shape[:-1]), vq_loss, perplexity

    @torch.no_grad()
    def reset_dead_codes(self, flat, probs):
        self.usage.mul_(self.usage_decay).add_(probs, alpha=1 - self.usage_decay)
        dead = self.usage < self.reset_frac / self.num_codes
        n_dead = int(dead.sum())
        if n_dead == 0:
            return
        picks = flat[torch.randint(0, flat.shape[0], (n_dead,), device=flat.device)]
        noise = 0.01 * picks.std() * torch.randn_like(picks)
        self.codebook.data[dead] = (picks + noise).to(self.codebook.dtype)
        self.usage[dead] = 1.0 / self.num_codes

    def lookup(self, indices):
        return self.codebook[indices]
