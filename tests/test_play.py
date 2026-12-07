import numpy as np
import torch

from eval.action_map import build_map, score_matrix
from play import WorldSession, keys_to_action
from wm.dynamics import DynamicsModel
from wm.tokenizer import VideoTokenizer

NAMES = ["LEFT+DOWN", "LEFT", "LEFT+UP", "DOWN", "NOOP", "UP", "RIGHT+DOWN", "RIGHT", "RIGHT+UP",
         "D", "A", "W", "S", "Q", "E"]


def test_keys_to_action_combinations():
    assert keys_to_action(set()) == "NOOP"
    assert keys_to_action({"Left"}) == "LEFT"
    assert keys_to_action({"Right"}) == "RIGHT"
    assert keys_to_action({"space"}) == "UP"
    assert keys_to_action({"Right", "Up"}) == "RIGHT+UP"
    assert keys_to_action({"Left", "space"}) == "LEFT+UP"
    assert keys_to_action({"Left", "Right"}) == "NOOP"
    assert keys_to_action({"a", "w"}) == "LEFT+UP"


def test_map_picks_specific_code():
    counts = np.zeros((15, 8))
    counts[NAMES.index("RIGHT"), 2] = 900
    counts[NAMES.index("RIGHT"), 0] = 100
    counts[NAMES.index("LEFT"), 5] = 500
    counts[NAMES.index("NOOP"), 0] = 800
    counts[NAMES.index("UP"), 3] = 300
    counts[NAMES.index("LEFT+UP"), 3] = 100
    counts[NAMES.index("LEFT+UP"), 6] = 200
    counts[NAMES.index("RIGHT+UP"), 7] = 400
    mapping, _ = build_map(counts, NAMES)
    assert mapping == {"NOOP": 0, "LEFT": 5, "RIGHT": 2, "UP": 3, "LEFT+UP": 6, "RIGHT+UP": 7}


def test_score_rewards_specificity_over_frequency():
    counts = np.zeros((2, 3))
    counts[0] = [600, 400, 0]
    counts[1] = [6000, 0, 4000]
    s = score_matrix(counts)
    assert s[0, 1] > s[0, 0]


class FakeData:
    def __init__(self, n=3, T=16, N=256, V=1000, A=8, device="cpu"):
        self.tokens = torch.randint(0, V, (n, T, N), device=device)
        self.actions = torch.randint(0, A, (n, T - 1), device=device)
        self.device = device

    def __len__(self):
        return self.tokens.shape[0]


def test_session_window_stays_bounded(monkeypatch):
    import play
    torch.manual_seed(0)
    dyn = DynamicsModel(vocab_size=1000, num_actions=8, num_patches=256, dim=32, depth=1, heads=2, max_frames=6).eval()
    tok = VideoTokenizer(dim=32, enc_depth=1, dec_depth=1, heads=2, max_frames=2).eval()
    monkeypatch.setattr(play, "decode_frames", lambda t, idx: torch.zeros(idx.shape[0], idx.shape[1], 64, 64, 3))
    session = WorldSession(dyn, tok, FakeData(), context=3, steps=2)
    assert session.tokens.shape == (1, 3, 256) and session.actions.shape == (1, 2)
    for i in range(10):
        frame = session.step(i % 8)
        assert frame.shape == (64, 64, 3) and frame.dtype == np.uint8
        assert session.tokens.shape[1] <= dyn.max_frames - 1
        assert session.actions.shape[1] == session.tokens.shape[1] - 1
