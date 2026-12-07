import math

import torch

from wm.quantizers import VectorQuantizer


def run(reset, steps=2000, seed=0):
    torch.manual_seed(seed)
    centers = torch.tensor([[math.cos(a), math.sin(a)] for a in torch.arange(8) * math.pi / 4]) * 4
    vq = VectorQuantizer(8, 2, reset_frac=0.1 if reset else 0.0)
    vq.codebook.data = 0.1 * torch.randn(8, 2) + torch.tensor([15.0, 15.0])
    opt = torch.optim.Adam(vq.parameters(), lr=1e-2)
    history = []
    for step in range(steps):
        z = centers[torch.randint(0, 8, (512,))] + 0.3 * torch.randn(512, 2)
        _, _, loss, ppl = vq.train()(z)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 400 == 0 or step == steps - 1:
            history.append((step, loss.item(), ppl.item()))
    err = torch.cdist(centers, vq.codebook.detach()).min(dim=1).values
    return history, err


def main():
    for reset in (False, True):
        history, err = run(reset)
        print(f"\n=== dead-code reset: {reset} ===")
        for step, loss, ppl in history:
            print(f"step {step:5d} | vq loss {loss:.4f} | perplexity {ppl:.2f} / 8")
        print(f"distance from each true cluster to nearest code: {[round(e, 2) for e in err.tolist()]}")


if __name__ == "__main__":
    main()
