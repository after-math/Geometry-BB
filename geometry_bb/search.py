"""Single-image PyTorch port of the original Geometry-BB search.

The classifier accepts raw [0, 1] pixels and returns a (1, classes) logit
tensor. Put any normalization inside the classifier. No training or I/O.
"""

from dataclasses import dataclass
from typing import Callable
import numpy as np
import torch
from .geometry import choose, linear_box_solution, scores


@dataclass
class Result:
    best: torch.Tensor | None
    l2: float
    forwards: int
    vjps: int
    prefix_cost: int
    initial_target: int
    selected_target: int
    local_class: int | None
    # Strict improvements in the FP32 trace, in chronological order.
    history: tuple[torch.Tensor, ...]

    _source: torch.Tensor
    _y: int

    @property
    def cost(self):
        return self.forwards + self.vjps

    @torch.no_grad()
    def verify(self, model64):
        """Check cached FP32 successes, best first, on a separate FP64 model.

        Returns the original FP32 pixels of the closest stable candidate and
        its distance. No offline feedback can enter the completed search.
        """
        if model64.training:
            raise ValueError("Use a double-precision model in eval mode")
        for point in reversed(self.history):
            z = model64(point.double())
            if z.dtype != torch.float64 or not torch.isfinite(z).all():
                raise ValueError("Expected finite FP64 logits")
            if int(z.argmax()) != self._y:
                return point, _distance(point, self._source)
        return None, float("inf")


def _distance(x, source):
    return float(torch.linalg.vector_norm(x.double() - source.double()))


def _wrong(z, *exclude):
    a = z[0].detach().clone()
    a[list(exclude)] = -torch.inf
    return int(a.argmax())


class _Trace:
    """Account for each and every full-model call, including failed steps."""

    def __init__(self, model, source, y, limit):
        self.model, self.source, self.y, self.limit = model, source, y, limit
        self.fw = self.vjp = 0
        self.best = self.best_z = None
        self.radius = float("inf")
        self.history = []

    @property
    def cost(self):
        return self.fw + self.vjp

    def reserve(self, n):
        if self.cost + n > self.limit:
            raise RuntimeError("Propagation budget exceeded")

    def evaluate(self, x):
        self.reserve(1)
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Expected finite raw pixels in [0,1]")
        self.fw += 1
        z = self.model(x)
        if (
            z.ndim != 2
            or z.shape[0] != 1
            or not 0 <= self.y < z.shape[1]
            or z.shape[1] < 3
        ):
            raise ValueError(
                "Expected one logit vector, at least three classes and a valid label"
            )
        if z.dtype != torch.float32 or not torch.isfinite(z).all():
            raise ValueError("Expected finite FP32 logits")
        if int(z.detach().argmax()) != self.y:
            r = _distance(x.detach(), self.source)
            if r < self.radius:
                self.best, self.best_z, self.radius = (
                    x.detach().clone(),
                    z.detach().clone(),
                    r,
                )
                self.history.append(self.best)
        return z

    @torch.enable_grad()
    def margins(self, x, target, refresh=False):
        self.reserve(3 if refresh else 2)
        point = x.detach().requires_grad_(True)
        z = self.evaluate(point)
        classes = [target]
        if refresh:
            classes.append(_wrong(z, self.y, target))
        pairs = {}
        for i, j in enumerate(classes):
            h = z[0, j] - z[0, self.y]
            (g,) = torch.autograd.grad(h, point, retain_graph=i + 1 < len(classes))
            self.vjp += 1
            if not torch.isfinite(g).all():
                raise ValueError("Non-finite input gradient")
            pairs[j] = (h.detach(), g.detach())
        return z.detach(), pairs


def _array(x):
    return x.detach().cpu().numpy()


def _plane_step(base, x, g, h):
    """Orient the halfspace away from base to project onto its boundary."""
    a, b, c = (_array(t).astype(np.float64) for t in (base, x, g))
    norm = np.linalg.norm(c.ravel())
    if norm == 0:
        return torch.zeros_like(base)
    sign = 1 if float(h) + np.sum(c * (a - b)) < 0 else -1
    u = sign * c / norm
    p, info = linear_box_solution(a, b, u, sign * float(h) / norm)
    if p is None:
        # The plane misses the box. Saturate only the nonzero coordinates.
        p = np.where(u > 0, 1.0, np.where(u < 0, 0.0, a))
    return torch.as_tensor(p - a, device=base.device, dtype=base.dtype)


def _proposal(x, source, h, g, projector):
    if projector is None:
        d1, d2 = (_plane_step(p, x, g, h) for p in (x, source))
    else:
        # The historical runs used AutoAttack's two-row FP32 projection_l2.
        points = torch.cat([x, source]).flatten(1)
        w = g.flatten(1).expand_as(points).contiguous()
        b = ((x * g).sum() - h).repeat(2)
        delta = projector(points, w, b).reshape(2, *x.shape[1:])
        d1, d2 = delta.split(1)
    a1, a2 = (d.norm().clamp_min(1e-8) for d in (d1, d2))
    alpha = (a1 / (a1 + a2)).clamp(max=0.1)
    return ((x + 1.05 * d1) * (1 - alpha) + (source + 1.05 * d2) * alpha).clamp(0, 1)


def _prefix(q, target, rule, projector):
    x = q.source.clone()
    step = 0
    # Two initial forwards, twelve complete updates and one extra VJP cost 39.
    while q.cost + 3 <= 40:
        z, pairs = q.margins(x, target, refresh=step == 5)
        if step == 5:
            first, alt = pairs
            if rule == "logit":
                target = alt if z[0, alt] > z[0, first] else first
            else:
                values = [
                    scores(_array(q.source), _array(x), _array(g), float(h))
                    for h, g in pairs.values()
                ]
                target = choose(first, alt, values, "V" if rule == "source" else "D")
        x = _fab_update(q, x, pairs[target], projector)
        step += 1
    return x, target


def _fab_update(q, x, pair, projector):
    proposal = _proposal(x, q.source, *pair, projector)
    z = q.evaluate(proposal)
    if int(z.argmax()) != q.y:
        return q.source + 0.9 * (proposal - q.source)
    return proposal


def _refine(q, seed, j):
    """Fixed-class BB, with the external Foolbox L2 trust-region solver."""
    from foolbox.attacks.brendel_bethge import L2Optimizer

    if int(q.evaluate(seed).argmax()) == q.y:
        raise ValueError(
            "A previously successful seed changed prediction. Check determinism."
        )
    solver = L2Optimizer()
    source = _array(q.source).reshape(-1)
    x = seed
    lr = 0.001
    normal = None
    for step in range(1, 1001):
        if q.cost + 2 > q.limit:
            break
        _, pair = q.margins(x, j)
        h, g = pair[j]
        # BB differentiates z_y - z_j, opposite to the prefix convention.
        grad = -_array(g).reshape(-1)
        normal = grad if normal is None else 0.2 * grad + 0.8 * normal
        if (step + 1) % 50 == 0:
            lr *= 0.5
        if not normal.any():
            break
        residual = float(h) * (1.1 if h < 0 else 0.9)
        delta = solver.solve(
            source, _array(x).reshape(-1), normal, 0.0, 1.0, residual, lr * x.numel()
        )
        x = (
            x + torch.as_tensor(delta, device=x.device, dtype=x.dtype).view_as(x)
        ).clamp(0, 1)


def _finish(q, clean_z):
    """Spend at most three additional forwards on the fixed final bracket."""
    if q.best is None:
        return
    a, b = q.source, q.best
    j = int(q.best_z.argmax())
    ha = float(clean_z[0, j] - clean_z[0, q.y])
    hb = float(q.best_z[0, j] - q.best_z[0, q.y])
    if not ha < 0 < hb:
        return
    for _ in range(3):
        den = hb - ha
        threshold = 1e-12 + 1e-7 * max(abs(ha), abs(hb))
        t = -ha / den if den > threshold else 0.5
        p = a + t * (b - a)
        if not 0 < t < 1 or torch.equal(p, a) or torch.equal(p, b):
            p = a + 0.5 * (b - a)
        if torch.equal(p, a) or torch.equal(p, b):
            break
        z = q.evaluate(p)
        h = float(z[0, j] - z[0, q.y])
        if h > 0:
            b, hb = p, h
        elif h < 0:
            a, ha = p, h
        else:
            break


@torch.no_grad()
def search(
    model,
    x0: torch.Tensor,
    y: int,
    budget: int = 100,
    *,
    rule: str = "source",
    projector: Callable | None = None
) -> Result:
    """Evaluate one clean-correct image with an independent 100 or 200 budget."""
    if budget not in (100, 200) or rule not in ("source", "distance", "logit"):
        raise ValueError("Choose budget 100 or 200 and rule source, distance or logit")
    if model.training or x0.ndim != 4 or x0.shape[0] != 1 or x0.dtype != torch.float32:
        raise ValueError("Expected model.eval() and one FP32 NCHW image")
    q = _Trace(model, x0.detach().clone(), int(y), budget - 3)
    clean_z = q.evaluate(q.source)
    if int(clean_z.argmax()) != q.y:
        raise ValueError("The clean image is misclassified")
    initial = _wrong(q.evaluate(q.source), q.y)
    x, target = _prefix(q, initial, rule, projector)
    prefix_cost = q.cost
    local = None
    if q.best is None:
        while q.cost + 3 <= q.limit:
            _, pairs = q.margins(x, target)
            x = _fab_update(q, x, pairs[target], projector)
    else:
        local = _wrong(q.best_z, q.y)
        _refine(q, q.best, local)
    q.limit = budget
    _finish(q, clean_z)
    return Result(
        q.best,
        q.radius,
        q.fw,
        q.vjp,
        prefix_cost,
        initial,
        target,
        local,
        tuple(q.history),
        q.source,
        q.y,
    )
