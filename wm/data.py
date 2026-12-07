import glob
import os
import queue
import threading

import numpy as np
import torch


class ClipDataset:
    def __init__(self, root, frames, split="train", val_shards=1):
        frame_files = sorted(glob.glob(os.path.join(root, "frames_*.npy")))
        action_files = sorted(glob.glob(os.path.join(root, "actions_*.npy")))
        assert frame_files and len(frame_files) == len(action_files), root
        if split == "train":
            frame_files, action_files = frame_files[:-val_shards], action_files[:-val_shards]
        else:
            frame_files, action_files = frame_files[-val_shards:], action_files[-val_shards:]
        self.frames = [np.load(f, mmap_mode="r") for f in frame_files]
        self.actions = [np.load(f, mmap_mode="r") for f in action_files]
        self.sizes = np.array([len(f) for f in self.frames])
        self.clip_len = self.frames[0].shape[1]
        self.window = frames
        assert frames <= self.clip_len

    def __len__(self):
        return int(self.sizes.sum())

    def get(self, shard, clip, start):
        end = start + self.window
        return self.frames[shard][clip, start:end], self.actions[shard][clip, start:end - 1]

    def sample(self, batch, rng):
        shards = rng.choice(len(self.frames), size=batch, p=self.sizes / self.sizes.sum())
        clips = rng.integers(0, self.sizes[shards])
        starts = rng.integers(0, self.clip_len - self.window + 1, size=batch)
        items = [self.get(s, c, t) for s, c, t in zip(shards, clips, starts)]
        frames = np.stack([f for f, _ in items])
        actions = np.stack([a for _, a in items])
        return torch.from_numpy(frames), torch.from_numpy(actions.astype(np.int64))

    def fixed_batches(self, batch, count):
        batch = min(batch, int(self.sizes[0]))
        count = min(count, int(self.sizes[0]) // batch)
        out = []
        for b in range(count):
            items = [self.get(0, b * batch + i, 0) for i in range(batch)]
            out.append((torch.from_numpy(np.stack([f for f, _ in items])),
                        torch.from_numpy(np.stack([a for _, a in items]).astype(np.int64))))
        return out


class Prefetcher:
    def __init__(self, dataset, batch, seed, depth=4):
        self.queue = queue.Queue(maxsize=depth)
        self.rng = np.random.default_rng(seed)
        self.dataset, self.batch = dataset, batch
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        while True:
            frames, actions = self.dataset.sample(self.batch, self.rng)
            self.queue.put((frames.pin_memory(), actions.pin_memory()))

    def next(self):
        return self.queue.get()


class TokenDataset:
    def __init__(self, root, frames, split="train", val_shards=1, device="cuda"):
        token_files = sorted(glob.glob(os.path.join(root, "tokens_*.npy")))
        latent_files = sorted(glob.glob(os.path.join(root, "latent_*.npy")))
        real_files = sorted(glob.glob(os.path.join(root, "actions_*.npy")))
        assert token_files and len(token_files) == len(latent_files) == len(real_files), root
        sl = slice(None, -val_shards) if split == "train" else slice(-val_shards, None)
        self.tokens = torch.from_numpy(np.concatenate([np.load(f) for f in token_files[sl]]).astype(np.int64)).to(device)
        self.actions = torch.from_numpy(np.concatenate([np.load(f) for f in latent_files[sl]]).astype(np.int64)).to(device)
        self.real_actions = torch.from_numpy(np.concatenate([np.load(f) for f in real_files[sl]]).astype(np.int64)).to(device)
        self.clip_len = self.tokens.shape[1]
        self.window = frames
        self.device = device
        assert frames <= self.clip_len

    def __len__(self):
        return self.tokens.shape[0]

    def gather(self, clips, starts):
        t = torch.arange(self.window, device=self.device)
        frame_idx = starts[:, None] + t[None]
        tokens = self.tokens[clips[:, None], frame_idx]
        actions = self.actions[clips[:, None], frame_idx[:, :-1]]
        real = self.real_actions[clips[:, None], frame_idx[:, :-1]]
        return tokens, actions, real

    def sample(self, batch, generator=None):
        clips = torch.randint(0, len(self), (batch,), device=self.device, generator=generator)
        starts = torch.randint(0, self.clip_len - self.window + 1, (batch,), device=self.device, generator=generator)
        return self.gather(clips, starts)

    def fixed_batches(self, batch, count):
        batch = min(batch, len(self))
        count = min(count, len(self) // batch)
        starts = torch.zeros(batch, dtype=torch.long, device=self.device)
        return [self.gather(torch.arange(b * batch, (b + 1) * batch, device=self.device), starts) for b in range(count)]


def to_float(frames, device):
    return frames.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)


def to_uint8(x):
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
