import torch

from wm.st_transformer import STTransformer

B, T, N, D = 2, 8, 16, 64


def make(causal=True):
    torch.manual_seed(0)
    return STTransformer(dim=D, depth=2, heads=4, max_frames=T, num_patches=N, causal=causal).double().eval()


def perturb_frame(x, t):
    y = x.clone()
    y[:, t] += torch.randn_like(y[:, t])
    return y


def test_shape_preserved():
    model = make()
    x = torch.randn(B, T, N, D, dtype=torch.float64)
    assert model(x).shape == (B, T, N, D)


def test_shorter_clip_than_max_frames():
    model = make()
    x = torch.randn(B, T // 2, N, D, dtype=torch.float64)
    assert model(x).shape == (B, T // 2, N, D)


def test_causal_past_unaffected_by_future():
    model = make(causal=True)
    x = torch.randn(B, T, N, D, dtype=torch.float64)
    t = 5
    with torch.no_grad():
        a, b = model(x), model(perturb_frame(x, t))
    assert torch.equal(a[:, :t], b[:, :t])
    assert not torch.allclose(a[:, t:], b[:, t:])


def test_non_causal_past_affected_by_future():
    model = make(causal=False)
    x = torch.randn(B, T, N, D, dtype=torch.float64)
    with torch.no_grad():
        a, b = model(x), model(perturb_frame(x, 5))
    assert not torch.allclose(a[:, :5], b[:, :5])


def test_spatial_mixing_within_frame():
    model = make()
    x = torch.randn(B, T, N, D, dtype=torch.float64)
    y = x.clone()
    y[:, 3, 0] += 1.0
    with torch.no_grad():
        a, b = model(x), model(y)
    assert not torch.allclose(a[:, 3, 1:], b[:, 3, 1:])


def test_cross_patch_cross_time_reach():
    model = make()
    x = torch.randn(B, T, N, D, dtype=torch.float64)
    y = x.clone()
    y[:, 2, 0] += 1.0
    with torch.no_grad():
        a, b = model(x), model(y)
    assert not torch.allclose(a[:, 6, 7], b[:, 6, 7])
    assert torch.equal(a[:, :2], b[:, :2])


def test_gradients_reach_all_parameters():
    model = make().train()
    x = torch.randn(B, T, N, D, dtype=torch.float64)
    model(x).pow(2).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_attention_batch_chunking_matches_unchunked(monkeypatch):
    import wm.st_transformer as st
    model = make()
    x = torch.randn(B, T, N, D, dtype=torch.float64)
    with torch.no_grad():
        full = model(x)
        monkeypatch.setattr(st, "MAX_BATCH_HEADS", 4 * 3)
        chunked = model(x)
    assert torch.allclose(full, chunked, atol=1e-12)
