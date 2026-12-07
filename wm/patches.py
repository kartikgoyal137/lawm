def patchify(x, patch):
    B, T, H, W, C = x.shape
    gh, gw = H // patch, W // patch
    x = x.reshape(B, T, gh, patch, gw, patch, C).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(B, T, gh * gw, patch * patch * C)


def unpatchify(x, patch, height, width, channels):
    B, T, N, _ = x.shape
    gh, gw = height // patch, width // patch
    x = x.reshape(B, T, gh, gw, patch, patch, channels).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(B, T, height, width, channels)
