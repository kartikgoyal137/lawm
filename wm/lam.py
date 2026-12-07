import torch
import torch.nn as nn

from wm.patches import patchify, unpatchify
from wm.quantizers import VectorQuantizer
from wm.st_transformer import STTransformer


class LatentActionModel(nn.Module):
    def __init__(
        self,
        image_size=64,
        patch=8,
        channels=3,
        dim=256,
        enc_depth=4,
        dec_depth=4,
        heads=4,
        max_frames=16,
        num_actions=8,
        action_dim=32,
        beta=0.25,
        grad_checkpoint=False,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch = patch
        self.channels = channels
        self.num_patches = (image_size // patch) ** 2
        self.num_actions = num_actions
        patch_dim = patch * patch * channels

        self.enc_embed = nn.Linear(patch_dim, dim)
        self.action_token = nn.Parameter(torch.randn(1, 1, 1, dim) * 0.02)
        self.encoder = STTransformer(dim, enc_depth, heads, max_frames, self.num_patches + 1, grad_checkpoint=grad_checkpoint)
        self.to_action = nn.Linear(dim, action_dim)
        self.vq = VectorQuantizer(num_actions, action_dim, beta=beta)

        self.dec_embed = nn.Linear(patch_dim, dim)
        self.action_embed = nn.Linear(action_dim, dim)
        self.decoder = STTransformer(dim, dec_depth, heads, max_frames, self.num_patches, grad_checkpoint=grad_checkpoint)
        self.head = nn.Linear(dim, patch_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def action_features(self, x):
        B, T = x.shape[:2]
        h = self.enc_embed(patchify(x, self.patch))
        tok = self.action_token.expand(B, T, 1, -1).to(h.dtype)
        h = self.encoder(torch.cat([tok, h], dim=2))
        return self.to_action(h[:, 1:, 0])

    def encode_actions(self, x):
        return self.vq(self.action_features(x))

    def decode(self, past, z_q):
        p = patchify(past, self.patch)
        h = self.dec_embed(p) + self.action_embed(z_q.to(self.action_embed.weight.dtype))[:, :, None]
        h = self.decoder(h)
        pred = p + self.head(h)
        return unpatchify(pred, self.patch, self.image_size, self.image_size, self.channels)

    def decode_indices(self, past, indices):
        return self.decode(past, self.vq.lookup(indices))

    def forward(self, x):
        z_q, indices, vq_loss, ppl = self.encode_actions(x)
        return self.decode(x[:, :-1], z_q), indices, vq_loss, ppl
