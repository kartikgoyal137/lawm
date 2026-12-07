import torch

from wm.tokenizer import VideoTokenizer

B, T = 2, 4


def make():
    torch.manual_seed(0)
    return VideoTokenizer(dim=64, enc_depth=2, dec_depth=2, heads=4, max_frames=T).eval()


def test_patchify_roundtrip_exact():
    tok = make()
    x = torch.randn(B, T, 64, 64, 3)
    p = tok.patchify(x)
    assert p.shape == (B, T, 256, 48)
    assert torch.equal(tok.unpatchify(p), x)


def test_patch_contains_contiguous_pixels():
    tok = make()
    x = torch.randn(B, T, 64, 64, 3)
    p = tok.patchify(x)
    row, col = 3, 5
    expected = x[:, :, row * 4:(row + 1) * 4, col * 4:(col + 1) * 4, :].reshape(B, T, 48)
    assert torch.equal(p[:, :, row * 16 + col], expected)


def test_forward_shapes_and_index_range():
    tok = make()
    x = torch.rand(B, T, 64, 64, 3) * 2 - 1
    recon, idx = tok(x)
    assert recon.shape == x.shape
    assert idx.shape == (B, T, 256)
    assert idx.min() >= 0 and idx.max() < tok.vocab_size


def test_decode_indices_matches_decode_codes():
    tok = make()
    x = torch.rand(B, T, 64, 64, 3) * 2 - 1
    with torch.no_grad():
        codes, idx = tok.encode(x)
        assert torch.allclose(tok.decode_indices(idx), tok.decode_codes(codes), atol=1e-5)


def test_encoder_tokens_are_causal():
    tok = make().double()
    x = torch.rand(B, T, 64, 64, 3, dtype=torch.float64) * 2 - 1
    y = x.clone()
    y[:, 2] = torch.rand_like(y[:, 2]) * 2 - 1
    with torch.no_grad():
        ca, _ = tok.encode(x)
        cb, _ = tok.encode(y)
    assert torch.equal(ca[:, :2], cb[:, :2])


def test_gradient_reaches_encoder_through_fsq():
    tok = make().train()
    x = torch.rand(B, T, 64, 64, 3) * 2 - 1
    recon, _ = tok(x)
    (recon - x).pow(2).mean().backward()
    assert tok.embed.weight.grad is not None and tok.embed.weight.grad.abs().sum() > 0
