import argparse
import json
import os
import time

import numpy as np
from procgen import ProcgenGym3Env

ACTION_NAMES = [
    "LEFT+DOWN", "LEFT", "LEFT+UP", "DOWN", "NOOP", "UP", "RIGHT+DOWN", "RIGHT", "RIGHT+UP",
    "D", "A", "W", "S", "Q", "E",
]

POLICY_PROBS = {
    0: 0.03,
    1: 0.12,
    2: 0.10,
    3: 0.03,
    4: 0.10,
    5: 0.10,
    6: 0.03,
    7: 0.25,
    8: 0.24,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=1_000_000)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--shard-clips", type=int, default=2000)
    p.add_argument("--max-hold", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-offset", type=int, default=0)
    p.add_argument("--out", default="data/coinrun")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    T, N = args.seq_len, args.num_envs
    target_clips = args.frames // T

    env = ProcgenGym3Env(
        num=N,
        env_name="coinrun",
        distribution_mode="easy",
        num_levels=0,
        start_level=0,
        rand_seed=args.seed,
    )

    act_ids = np.array(list(POLICY_PROBS.keys()))
    act_p = np.array(list(POLICY_PROBS.values()))
    act_p = act_p / act_p.sum()

    _, obs, _ = env.observe()
    frame_buf = [[obs["rgb"][i].copy()] for i in range(N)]
    action_buf = [[] for _ in range(N)]
    cur_action = rng.choice(act_ids, size=N, p=act_p)
    hold_left = rng.integers(1, args.max_hold + 1, size=N)

    shard_frames, shard_actions = [], []
    n_clips, n_shards, n_dropped = 0, 0, 0
    t0 = time.time()

    def flush():
        nonlocal shard_frames, shard_actions, n_shards
        if not shard_frames:
            return
        np.save(os.path.join(args.out, f"frames_{args.shard_offset + n_shards:04d}.npy"), np.stack(shard_frames))
        np.save(os.path.join(args.out, f"actions_{args.shard_offset + n_shards:04d}.npy"), np.stack(shard_actions).astype(np.uint8))
        n_shards += 1
        shard_frames, shard_actions = [], []

    while n_clips < target_clips:
        expired = hold_left <= 0
        if expired.any():
            k = int(expired.sum())
            cur_action[expired] = rng.choice(act_ids, size=k, p=act_p)
            hold_left[expired] = rng.integers(1, args.max_hold + 1, size=k)
        hold_left -= 1

        env.act(cur_action.astype(np.int32))
        _, obs, first = env.observe()
        frames = obs["rgb"]

        for i in range(N):
            if first[i]:
                if len(frame_buf[i]) > 1:
                    n_dropped += 1
                frame_buf[i] = [frames[i].copy()]
                action_buf[i] = []
                continue
            action_buf[i].append(cur_action[i])
            frame_buf[i].append(frames[i].copy())
            if len(frame_buf[i]) == T:
                shard_frames.append(np.stack(frame_buf[i]))
                shard_actions.append(np.array(action_buf[i]))
                n_clips += 1
                frame_buf[i] = [frames[i].copy()]
                action_buf[i] = []
                if len(shard_frames) >= args.shard_clips:
                    flush()
                    rate = n_clips * T / (time.time() - t0)
                    print(f"shard {n_shards:4d} | clips {n_clips}/{target_clips} | {rate:,.0f} frames/s | dropped {n_dropped}")
                if n_clips >= target_clips:
                    break
    flush()

    meta = dict(
        env="coinrun", distribution_mode="easy", seq_len=T, clips=n_clips, shards=n_shards,
        num_envs=N, max_hold=args.max_hold, seed=args.seed, shard_offset=args.shard_offset, action_names=ACTION_NAMES,
        policy_probs={ACTION_NAMES[k]: v for k, v in POLICY_PROBS.items()}, dropped_partial_clips=n_dropped,
    )
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {n_clips} clips ({n_clips * T:,} frames) in {n_shards} shards, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
