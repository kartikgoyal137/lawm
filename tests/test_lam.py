import math

import numpy as np
import torch

from wm.lam import LatentActionModel
from wm.metrics import confusion, mutual_information

B, T = 2, 6


def make():
    torch.manual_seed(0)
    return LatentActionModel(dim=64, enc_depth=2, dec_depth=2, heads=4, max_frames=T, action_dim=8).eval()


def frames(dtype=torch.float32):
    return torch.rand(B, T, 64, 64, 3, dtype=dtype) * 2 - 1


def randomize_head(lam):
    torch.nn.init.normal_(lam.head.weight, std=0.02)


def test_shapes():
    lam = make()
    x = frames()
    recon, idx, vq_loss, ppl = lam(x)
    assert recon.shape == (B, T - 1, 64, 64, 3)
    assert idx.shape == (B, T - 1)
    assert idx.min() >= 0 and idx.max() < lam.num_actions
    assert vq_loss.ndim == 0 and 1.0 <= ppl.item() <= lam.num_actions


def test_zero_head_is_copy_baseline():
    lam = make()
    x = frames()
    recon, _, _, _ = lam(x)
    assert torch.equal(recon, x[:, :-1])


def test_action_encoder_is_causal():
    lam = make().double()
    x = frames(torch.float64)
    y = x.clone()
    y[:, 4] = torch.rand_like(y[:, 4]) * 2 - 1
    with torch.no_grad():
        a, b = lam.action_features(x), lam.action_features(y)
    assert torch.equal(a[:, :3], b[:, :3])
    assert not torch.allclose(a[:, 3], b[:, 3])


def test_decoder_never_sees_its_target():
    lam = make().double()
    randomize_head(lam)
    x = frames(torch.float64)
    idx = torch.randint(0, lam.num_actions, (B, T - 1))
    y = x.clone()
    y[:, 3] = torch.rand_like(y[:, 3]) * 2 - 1
    with torch.no_grad():
        a = lam.decode_indices(x[:, :-1], idx)
        b = lam.decode_indices(y[:, :-1], idx)
    assert torch.equal(a[:, :3], b[:, :3])
    assert not torch.allclose(a[:, 3], b[:, 3])


def test_action_changes_prediction():
    lam = make().double()
    randomize_head(lam)
    x = frames(torch.float64)
    idx = torch.zeros(B, T - 1, dtype=torch.long)
    idx2 = idx.clone()
    idx2[:, 2] = 1
    with torch.no_grad():
        a = lam.decode_indices(x[:, :-1], idx)
        b = lam.decode_indices(x[:, :-1], idx2)
    assert torch.equal(a[:, :2], b[:, :2])
    assert not torch.allclose(a[:, 2], b[:, 2])


def test_gradient_reaches_action_encoder():
    lam = make().train()
    randomize_head(lam)
    x = frames()
    recon, _, vq_loss, _ = lam(x)
    ((recon - x[:, 1:]).pow(2).mean() + vq_loss).backward()
    assert lam.enc_embed.weight.grad.abs().sum() > 0
    assert lam.action_token.grad.abs().sum() > 0


def test_mutual_information_perfect_and_independent():
    real = np.repeat(np.arange(8), 64)
    mi, nmi, hu, ha = mutual_information(confusion(real, real, 8, 8))
    assert math.isclose(mi, 3.0, rel_tol=1e-9) and math.isclose(nmi, 1.0, rel_tol=1e-9)
    latent = np.tile(np.arange(8), 64)
    mi, nmi, _, _ = mutual_information(confusion(real, latent, 8, 8))
    assert abs(mi) < 1e-9 and abs(nmi) < 1e-9
