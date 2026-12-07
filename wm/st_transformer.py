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

    def forward(self, x, causal=False):
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.q_norm(q), self.k_norm(k)
        chunk = max(1, MAX_BATCH_HEADS // self.heads)
        if B <= chunk:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        else:
            out = torch.cat([
                F.scaled_dot_product_attention(qc, kc, vc, is_causal=causal)
                for qc, kc, vc in zip(q.split(chunk), k.split(chunk), v.split(chunk))
            ])
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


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

    def forward(self, x):
        B, T, N, D = x.shape

        h = self.norm_s(x).reshape(B * T, N, D)
        x = x + self.attn_s(h, causal=False).view(B, T, N, D)

        h = self.norm_t(x).transpose(1, 2).reshape(B * N, T, D)
        h = self.attn_t(h, causal=self.causal).view(B, N, T, D).transpose(1, 2)
        x = x + h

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


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
