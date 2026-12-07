import math

import torch

from wm.quantizers import FSQ, VectorQuantizer


def test_fsq_codebook_size():
    assert FSQ((8, 5, 5, 5)).num_codes == 1000


def test_fsq_outputs_on_grid():
    fsq = FSQ((8, 5, 5, 5))
    z_q, _ = fsq(torch.randn(4096, 4) * 3)
    ints = z_q * fsq.half_width
    assert torch.allclose(ints, ints.round(), atol=1e-5)
    assert (ints.round() >= -fsq.half_width).all()
    assert (ints.round() <= fsq.levels - 1 - fsq.half_width).all()


def test_fsq_index_roundtrip():
    fsq = FSQ((8, 5, 5, 5))
    z_q, idx = fsq(torch.randn(4096, 4) * 3)
    assert idx.min() >= 0 and idx.max() < fsq.num_codes
    assert torch.allclose(fsq.indices_to_codes(idx), z_q, atol=1e-6)


def test_fsq_all_codes_reachable():
    fsq = FSQ((8, 5, 5, 5))
    all_idx = torch.arange(fsq.num_codes)
    codes = fsq.indices_to_codes(all_idx) * fsq.half_width
    offset = torch.where(fsq.levels % 2 == 0, 0.5, 0.0)
    half_l = (fsq.levels.float() - 1) * (1 - fsq.eps) / 2
    shift = torch.atanh(offset / half_l)
    z = torch.atanh((0.9 * codes + offset) / half_l) - shift
    _, idx = fsq(z)
    assert torch.equal(idx, all_idx)


def test_fsq_gradient_nonzero():
    fsq = FSQ((8, 5, 5, 5))
    z = torch.randn(256, 4, requires_grad=True)
    z_q, _ = fsq(z)
    z_q.sum().backward()
    assert (z.grad.abs() > 0).all()


def test_vq_nearest_matches_bruteforce():
    vq = VectorQuantizer(8, 16)
    z = torch.randn(512, 16)
    _, idx, _, _ = vq.eval()(z)
    brute = torch.cdist(z, vq.codebook.detach()).argmin(dim=1)
    assert torch.equal(idx, brute)


def test_vq_forward_is_codebook_entry():
    vq = VectorQuantizer(8, 16).eval()
    z = torch.randn(512, 16)
    z_q, idx, _, _ = vq(z)
    assert torch.allclose(z_q, vq.codebook[idx].detach(), atol=1e-6)


def test_vq_straight_through_gradient_is_identity():
    vq = VectorQuantizer(8, 16).eval()
    z = torch.randn(64, 16, requires_grad=True)
    w = torch.randn(64, 16)
    z_q, _, _, _ = vq(z)
    (z_q * w).sum().backward()
    assert torch.allclose(z.grad, w)


def test_vq_codebook_loss_pulls_codes_toward_data():
    torch.manual_seed(0)
    vq = VectorQuantizer(8, 16).eval()
    z = torch.randn(512, 16) + 3.0
    opt = torch.optim.SGD(vq.parameters(), lr=0.5)
    before = torch.cdist(z, vq.codebook.detach()).min(dim=1).values.mean()
    for _ in range(20):
        _, _, loss, _ = vq(z)
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = torch.cdist(z, vq.codebook.detach()).min(dim=1).values.mean()
    assert after < before


def test_vq_perplexity_uniform_usage_equals_k():
    vq = VectorQuantizer(8, 16).eval()
    z = vq.codebook.detach().repeat(100, 1)
    _, _, _, ppl = vq(z)
    assert math.isclose(ppl.item(), 8.0, rel_tol=1e-4)


def test_vq_dead_code_reset_revives_collapsed_codebook():
    torch.manual_seed(0)
    vq = VectorQuantizer(8, 2, usage_decay=0.5)
    centers = torch.tensor([[math.cos(a), math.sin(a)] for a in torch.arange(8) * math.pi / 4]) * 5
    vq.codebook.data[:] = torch.tensor([10.0, 10.0])
    vq.codebook.data[0] = 0.0
    z = (centers[torch.randint(0, 8, (2048,))] + 0.1 * torch.randn(2048, 2))
    _, _, _, ppl_before = vq.eval()(z)
    vq.train()
    for _ in range(10):
        vq(z)
    _, _, _, ppl_after = vq.eval()(z)
    assert ppl_before.item() < 1.5
    assert ppl_after.item() > 3.0
