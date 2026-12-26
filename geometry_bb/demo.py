"""Tiny deterministic example. No downloads or external data."""

import torch
from .search import search


class Planes(torch.nn.Module):
    """The closest decision plane to (0.2, 0.2) lies at x[1] = 0.4."""

    def forward(self, x):
        a, b = x.flatten(1).unbind(1)
        return torch.stack((0 * a, a - 0.65, b - 0.4), dim=1)


def main():
    point = torch.tensor([[[[0.2, 0.2]]]], dtype=torch.float32)
    result = search(Planes().eval(), point, 0)
    stable, r = result.verify(Planes().double().eval())
    print(
        f"Prefix {result.prefix_cost} | {result.forwards} forwards + {result.vjps} VJPs = {result.cost}/100"
    )
    print(f"FP32 L2 {result.l2:.8f} | Stable L2 {r:.8f} | Analytic infimum 0.2")
    if stable is None or abs(r - 0.2) > 1e-4:
        raise RuntimeError("Sanity check failed")


if __name__ == "__main__":
    main()
