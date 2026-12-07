import json

import numpy as np

from wm.data import ClipDataset


def make_data(tmp_path, shards=3, clips=10, T=16):
    rng = np.random.default_rng(0)
    for s in range(shards):
        np.save(tmp_path / f"frames_{s:04d}.npy", rng.integers(0, 255, (clips, T, 64, 64, 3), dtype=np.uint8))
        np.save(tmp_path / f"actions_{s:04d}.npy", rng.integers(0, 9, (clips, T - 1), dtype=np.uint8))
    json.dump({"action_names": [str(i) for i in range(15)]}, open(tmp_path / "meta.json", "w"))
    return str(tmp_path)


def test_fixed_batches_capped_to_shard_size(tmp_path):
    val = ClipDataset(make_data(tmp_path), 8, "val")
    batches = val.fixed_batches(4, 8)
    assert len(batches) == 2
    assert all(f.shape == (4, 8, 64, 64, 3) and a.shape == (4, 7) for f, a in batches)


def test_fixed_batches_batch_larger_than_shard(tmp_path):
    val = ClipDataset(make_data(tmp_path), 8, "val")
    batches = val.fixed_batches(64, 8)
    assert len(batches) == 1 and batches[0][0].shape[0] == 10


def test_sample_shapes_and_alignment(tmp_path):
    train = ClipDataset(make_data(tmp_path), 8, "train")
    frames, actions = train.sample(5, np.random.default_rng(0))
    assert frames.shape == (5, 8, 64, 64, 3) and actions.shape == (5, 7)
    assert len(train) == 20
