import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

MAX_BATCH_HEADS = 65535


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

    def heads_of(self, x):
        B, L, _ = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]

    def attend(self, q, k, v, causal=False):
        chunk = max(1, MAX_BATCH_HEADS // self.heads)
        if q.shape[0] <= chunk:
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return torch.cat([
            F.scaled_dot_product_attention(qc, kc, vc, is_causal=causal)
            for qc, kc, vc in zip(q.split(chunk), k.split(chunk), v.split(chunk))
        ])

    def merge(self, out):
        B, _, L, _ = out.shape
        return self.proj(out.transpose(1, 2).reshape(B, L, self.heads * self.head_dim))

    def forward(self, x, causal=False):
        q, k, v = self.heads_of(x)
        return self.merge(self.attend(q, k, v, causal))


class MLP(nn.Module):
    def __init__(self, dim, ratio=4):
        super().__init__()
        self.fc1 = nn.Linear(dim, ratio * dim)
        self.fc2 = nn.Linear(ratio * dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class STBlock(nn.Module):
    def __init__(self, dim, heads, causal=True, mlp_ratio=4):
        super().__init__()
        self.causal = causal
        self.norm_s = nn.RMSNorm(dim)
        self.attn_s = Attention(dim, heads)
        self.norm_t = nn.RMSNorm(dim)
        self.attn_t = Attention(dim, heads)
        self.norm_m = nn.RMSNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

    def forward(self, x, kv_out=None):
        B, T, N, D = x.shape

        h = self.norm_s(x).reshape(B * T, N, D)
        x = x + self.attn_s(h, causal=False).view(B, T, N, D)

        h = self.norm_t(x).transpose(1, 2).reshape(B * N, T, D)
        q, k, v = self.attn_t.heads_of(h)
        if kv_out is not None:
            kv_out.append((k, v))
        h = self.attn_t.merge(self.attn_t.attend(q, k, v, self.causal))
        x = x + h.view(B, N, T, D).transpose(1, 2)

        return x + self.mlp(self.norm_m(x))

    def forward_last(self, x, kv):
        B, _, N, D = x.shape

        h = self.norm_s(x).reshape(B, N, D)
        x = x + self.attn_s(h, causal=False).view(B, 1, N, D)

        h = self.norm_t(x).reshape(B * N, 1, D)
        q, k, v = self.attn_t.heads_of(h)
        k = torch.cat([kv[0], k], dim=2)
        v = torch.cat([kv[1], v], dim=2)
        h = self.attn_t.merge(self.attn_t.attend(q, k, v, causal=False))
        x = x + h.view(B, 1, N, D)

        return x + self.mlp(self.norm_m(x))


class STTransformer(nn.Module):
    def __init__(self, dim, depth, heads, max_frames, num_patches, causal=True, mlp_ratio=4, grad_checkpoint=False):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.pos_t = nn.Parameter(torch.zeros(1, max_frames, 1, dim))
        self.pos_s = nn.Parameter(torch.zeros(1, 1, num_patches, dim))
        self.blocks = nn.ModuleList(STBlock(dim, heads, causal, mlp_ratio) for _ in range(depth))
        self.norm = nn.RMSNorm(dim)
        self.apply(_init_weights)
        nn.init.normal_(self.pos_t, std=0.02)
        nn.init.normal_(self.pos_s, std=0.02)

    def forward(self, x):
        T = x.shape[1]
        x = x + self.pos_t[:, :T] + self.pos_s
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.norm(x)

    def prefill(self, x):
        T = x.shape[1]
        x = x + self.pos_t[:, :T] + self.pos_s
        cache = []
        for block in self.blocks:
            kv = []
            x = block(x, kv)
            cache.append(kv[0])
        return cache

    def forward_last(self, x, cache, t):
        x = x + self.pos_t[:, t:t + 1] + self.pos_s
        for block, kv in zip(self.blocks, cache):
            x = block.forward_last(x, kv)
        return self.norm(x)


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
