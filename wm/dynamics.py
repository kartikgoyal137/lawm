import math

import torch
import torch.nn as nn

from wm.st_transformer import STTransformer


def mask_schedule(r):
    return torch.cos(math.pi / 2 * r) if torch.is_tensor(r) else math.cos(math.pi / 2 * r)


class DynamicsModel(nn.Module):
    def __init__(
        self,
        vocab_size=1000,
        num_actions=8,
        num_patches=256,
        dim=512,
        depth=12,
        heads=8,
        max_frames=16,
        grad_checkpoint=False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_id = vocab_size
        self.num_actions = num_actions
        self.no_action = num_actions
        self.num_patches = num_patches
        self.max_frames = max_frames

        self.token_embed = nn.Embedding(vocab_size + 1, dim)
        self.action_embed = nn.Embedding(num_actions + 1, dim)
        self.transformer = STTransformer(dim, depth, heads, max_frames, num_patches, grad_checkpoint=grad_checkpoint)
        self.head = nn.Linear(dim, vocab_size)
        nn.init.normal_(self.token_embed.weight, std=0.02)
        nn.init.normal_(self.action_embed.weight, std=0.02)

    def frame_actions(self, actions, frames):
        B = actions.shape[0]
        first = torch.full((B, 1), self.no_action, dtype=actions.dtype, device=actions.device)
        return torch.cat([first, actions[:, :frames - 1]], dim=1)

    def forward(self, tokens, actions):
        T = tokens.shape[1]
        h = self.token_embed(tokens) + self.action_embed(self.frame_actions(actions, T))[:, :, None]
        return self.head(self.transformer(h))

    def random_mask(self, tokens, generator=None):
        B, T, N = tokens.shape
        u = torch.rand(B, T, 1, device=tokens.device, generator=generator)
        rate = mask_schedule(u)
        mask = torch.rand(B, T, N, device=tokens.device, generator=generator) < rate
        return torch.where(mask, torch.full_like(tokens, self.mask_id), tokens), mask

    def corrupt_context(self, tokens, prob, generator=None):
        if prob <= 0:
            return tokens
        noise = torch.rand(tokens.shape, device=tokens.device, generator=generator) < prob
        random_tokens = torch.randint(0, self.vocab_size, tokens.shape, device=tokens.device, generator=generator)
        return torch.where(noise, random_tokens, tokens)

    @torch.no_grad()
    def sample_next_frame(self, context, actions, steps=8, temperature=1.0, choice_temperature=4.5, generator=None,
                          use_cache=True):
        B, t, N = context.shape
        assert actions.shape[1] == t
        frame = torch.full((B, 1, N), self.mask_id, dtype=context.dtype, device=context.device)
        fixed = torch.zeros(B, N, dtype=torch.bool, device=context.device)
        if use_cache:
            frame_acts = self.action_embed(self.frame_actions(actions, t + 1))
            cache = self.transformer.prefill(self.token_embed(context) + frame_acts[:, :t, None])
            new_act = frame_acts[:, t:t + 1, None]
        for s in range(steps):
            if use_cache:
                h = self.transformer.forward_last(self.token_embed(frame) + new_act, cache, t)
                logits = self.head(h)[:, 0].float()
            else:
                logits = self(torch.cat([context, frame], dim=1), actions)[:, -1].float()
            if temperature <= 0:
                sampled = logits.argmax(-1)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                sampled = torch.multinomial(probs.view(-1, self.vocab_size), 1, generator=generator).view(B, N)
            conf = torch.softmax(logits, dim=-1).gather(-1, sampled[..., None]).squeeze(-1).log()
            anneal = choice_temperature * (1 - (s + 1) / steps)
            if anneal > 0:
                u = torch.rand(conf.shape, device=conf.device, generator=generator).clamp_(1e-20, 1)
                conf = conf + anneal * -torch.log(-torch.log(u))
            current = frame[:, 0]
            sampled = torch.where(fixed, current, sampled)
            conf = torch.where(fixed, torch.full_like(conf, float("inf")), conf)
            n_masked = int(math.floor(N * mask_schedule((s + 1) / steps)))
            keep = torch.ones_like(fixed)
            if n_masked > 0:
                lowest = conf.topk(n_masked, dim=-1, largest=False).indices
                keep.scatter_(1, lowest, False)
            fixed = keep
            frame = torch.where(keep, sampled, torch.full_like(sampled, self.mask_id))[:, None]
        return frame[:, 0]

    @torch.no_grad()
    def rollout(self, context, actions, steps=8, temperature=1.0, generator=None):
        tokens = context
        t0 = context.shape[1]
        for k in range(actions.shape[1] - t0 + 1):
            end = t0 + k
            start = max(0, end - (self.max_frames - 1))
            nxt = self.sample_next_frame(tokens[:, start:end], actions[:, start:end], steps, temperature, generator=generator)
            tokens = torch.cat([tokens, nxt[:, None]], dim=1)
        return tokens
