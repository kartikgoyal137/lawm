import torch

from scripts.pretokenize import encode_actions


class RecordingLAM:
    def __init__(self):
        self.windows = []

    def encode_actions(self, x):
        self.windows.append(x[0, :, 0, 0, 0].tolist())
        idx = x[:, 1:, 0, 0, 0].long()
        return None, idx, None, None


def test_two_frame_window_labels_each_transition_alone():
    T = 6
    x = torch.arange(T, dtype=torch.float32).view(1, T, 1, 1, 1).expand(2, T, 2, 2, 3).contiguous()
    lam = RecordingLAM()
    out = encode_actions(lam, x, window=2)
    assert out[0].tolist() == [1, 2, 3, 4, 5]
    assert lam.windows == [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]
