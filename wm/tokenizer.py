import torch.nn as nn

from wm.quantizers import FSQ
from wm.st_transformer import STTransformer


class VideoTokenizer(nn.Module):
    def __init__(
        self,
        image_size=64,
        patch=4,
        channels=3,
        dim=384,
        enc_depth=6,
        dec_depth=6,
        heads=6,
        max_frames=16,
        levels=(8, 5, 5, 5),
        grad_checkpoint=False,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch = patch
        self.channels = channels
        self.grid = image_size // patch
        self.num_patches = self.grid * self.grid
        patch_dim = patch * patch * channels

        self.fsq = FSQ(levels)
        self.embed = nn.Linear(patch_dim, dim)
        self.encoder = STTransformer(dim, enc_depth, heads, max_frames, self.num_patches, grad_checkpoint=grad_checkpoint)
        self.to_code = nn.Linear(dim, self.fsq.dim)
        self.from_code = nn.Linear(self.fsq.dim, dim)
        self.decoder = STTransformer(dim, dec_depth, heads, max_frames, self.num_patches, grad_checkpoint=grad_checkpoint)
        self.to_pixels = nn.Linear(dim, patch_dim)

    @property
    def vocab_size(self):
        return self.fsq.num_codes

    def patchify(self, x):
        B, T, H, W, C = x.shape
        p, g = self.patch, self.grid
        x = x.reshape(B, T, g, p, g, p, C).permute(0, 1, 2, 4, 3, 5, 6)
        return x.reshape(B, T, g * g, p * p * C)

    def unpatchify(self, x):
        B, T, N, _ = x.shape
        p, g, C = self.patch, self.grid, self.channels
        x = x.reshape(B, T, g, g, p, p, C).permute(0, 1, 2, 4, 3, 5, 6)
        return x.reshape(B, T, g * p, g * p, C)

    def encode(self, x):
        h = self.encoder(self.embed(self.patchify(x)))
        return self.fsq(self.to_code(h))

    def decode_codes(self, codes):
        h = self.decoder(self.from_code(codes.to(self.from_code.weight.dtype)))
        return self.unpatchify(self.to_pixels(h))

    def decode_indices(self, indices):
        return self.decode_codes(self.fsq.indices_to_codes(indices))

    def forward(self, x):
        codes, indices = self.encode(x)
        return self.decode_codes(codes), indices
