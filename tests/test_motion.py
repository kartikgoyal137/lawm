import numpy as np
import torch

from wm.motion import MOTION_NAMES, motion_class, scene_shift


def test_scene_shift_recovers_known_roll():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    frames = np.stack([base, np.roll(base, shift=(1, -2), axis=(0, 1))])[None]
    shift = scene_shift(torch.from_numpy(frames))
    assert shift.shape == (1, 1, 2)
    assert tuple(shift[0, 0]) == (2, -1)


def test_motion_class_names():
    shifts = np.array([[[1, 0], [-1, -2], [0, 0], [3, 2]]])
    names = [MOTION_NAMES[c] for c in motion_class(shifts)[0]]
    assert names == ["right", "left+up", "still", "right+down"]
