import math

import torch

from wm.dynamics import DynamicsModel, mask_schedule

B, T, N, V, A = 2, 5, 16, 50, 8


def make():
    torch.manual_seed(0)
    return DynamicsModel(vocab_size=V, num_actions=A, num_patches=N, dim=64, depth=2, heads=4, max_frames=T).eval()


def data(dtype=torch.long):
    tokens = torch.randint(0, V, (B, T, N))
    actions = torch.randint(0, A, (B, T - 1))
    return tokens, actions


def test_logit_shape():
    model = make()
    tokens, actions = data()
    assert model(tokens, actions).shape == (B, T, N, V)


def test_frames_causal_in_tokens():
    model = make().double()
    tokens, actions = data()
    other = tokens.clone()
    other[:, 3] = torch.randint(0, V, (B, N))
    with torch.no_grad():
        a, b = model(tokens, actions), model(other, actions)
    assert torch.equal(a[:, :3], b[:, :3])
    assert not torch.allclose(a[:, 3], b[:, 3])


def test_action_affects_only_following_frames():
    model = make().double()
    tokens, actions = data()
    other = actions.clone()
    other[:, 2] = (other[:, 2] + 1) % A
    with torch.no_grad():
        a, b = model(tokens, actions), model(tokens, other)
    assert torch.equal(a[:, :3], b[:, :3])
    assert not torch.allclose(a[:, 3], b[:, 3])


def test_mask_schedule_endpoints_and_monotone():
    assert mask_schedule(0.0) == 1.0
    assert abs(mask_schedule(1.0)) < 1e-12
    r = torch.linspace(0, 1, 101)
    assert (mask_schedule(r)[1:] <= mask_schedule(r)[:-1]).all()


def test_random_mask_uses_mask_id_and_per_frame_rates():
    model = make()
    tokens = torch.randint(0, V, (256, T, 400))
    inputs, mask = model.random_mask(tokens)
    assert torch.equal(inputs[mask], torch.full_like(inputs[mask], model.mask_id))
    assert torch.equal(inputs[~mask], tokens[~mask])
    rates = mask.float().mean(-1)
    assert rates.std() > 0.2
    expected = 2 / math.pi
    assert abs(mask.float().mean().item() - expected) < 0.03


def test_greedy_one_step_sampling_is_argmax():
    model = make()
    tokens, actions = data()
    ctx = tokens[:, :-1]
    pred = model.sample_next_frame(ctx, actions, steps=1, temperature=0.0)
    masked = torch.cat([ctx, torch.full((B, 1, N), model.mask_id)], dim=1)
    with torch.no_grad():
        expected = model(masked, actions)[:, -1].argmax(-1)
    assert torch.equal(pred, expected)


def test_sampling_outputs_valid_tokens():
    model = make()
    tokens, actions = data()
    pred = model.sample_next_frame(tokens[:, :-1], actions, steps=4, temperature=1.0)
    assert pred.shape == (B, N)
    assert pred.min() >= 0 and pred.max() < V


def test_rollout_extends_with_sliding_window():
    model = make()
    tokens, _ = data()
    long_actions = torch.randint(0, A, (B, 8))
    out = model.rollout(tokens[:, :2], long_actions, steps=2)
    assert out.shape == (B, 9, N)
    assert torch.equal(out[:, :2], tokens[:, :2])


def test_gradients_reach_embeddings():
    model = make().train()
    tokens, actions = data()
    inputs, mask = model.random_mask(tokens)
    logits = model(inputs, actions)
    torch.nn.functional.cross_entropy(logits[mask], tokens[mask]).backward()
    assert model.token_embed.weight.grad.abs().sum() > 0
    assert model.action_embed.weight.grad.abs().sum() > 0


def test_masked_loss_accepts_wrapper_without_len():
    from train.train_dynamics import masked_loss

    class NoLen:
        def __init__(self, inner):
            self.inner = inner

        def __len__(self):
            raise TypeError("no len")

        def __call__(self, *a):
            return self.inner(*a)

    model = make()
    tokens, actions = data()
    loss, acc, frac = masked_loss(model, tokens, actions, forward=NoLen(model))
    assert loss.item() > 0


def test_cached_last_frame_matches_full_forward():
    model = make().double()
    tokens, actions = data()
    t = T - 1
    ctx = tokens[:, :t]
    frame = tokens[:, t:t + 1].clone()
    frame[:, :, ::3] = model.mask_id
    with torch.no_grad():
        full = model(torch.cat([ctx, frame], dim=1), actions)[:, -1]
        fa = model.action_embed(model.frame_actions(actions, t + 1))
        cache = model.transformer.prefill(model.token_embed(ctx) + fa[:, :t, None])
        cached = model.head(model.transformer.forward_last(model.token_embed(frame) + fa[:, t:t + 1, None], cache, t))[:, 0]
    assert torch.allclose(full, cached, atol=1e-10)


def test_cached_sampling_equals_uncached_greedy():
    model = make().double()
    tokens, actions = data()
    for t in (1, 3, T - 1):
        ga, gb = torch.Generator().manual_seed(t), torch.Generator().manual_seed(t)
        a = model.sample_next_frame(tokens[:, :t], actions[:, :t], steps=4, temperature=0.0, generator=ga, use_cache=True)
        b = model.sample_next_frame(tokens[:, :t], actions[:, :t], steps=4, temperature=0.0, generator=gb, use_cache=False)
        assert torch.equal(a, b)
