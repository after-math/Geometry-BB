"""Source-anchored halfspace score and two-candidate selection.

Adapted from the original geometry.py and native_core.py. The local error
halfspace is h + <g, p - x> >= 0, with h = z_j(x) - z_y(x).
"""

import numpy as np
from scipy.optimize import brentq


def energy(p, x0):
    return 0.5 * float(np.sum((p - x0) ** 2))


def linear_box_solution(x0, x, g, h):
    """Return the projection of x0 onto the unit box intersected with the halfspace."""
    if np.shape(x0) != np.shape(x) or np.shape(g) != np.shape(x):
        raise ValueError("x0, x and g must have identical shapes")
    shape = np.asarray(x).shape
    x0, x, g = [np.asarray(a, dtype=np.float64).ravel() for a in (x0, x, g)]

    def point(lam):
        return np.clip(x0 + lam * g, 0, 1)

    def margin(lam):
        return float(h + g @ (point(lam) - x))

    if margin(0) >= 0:
        lam = 0.0
    elif float(h + g @ (np.where(g >= 0, 1.0, 0.0) - x)) < 0:
        return None, dict(feasible=False, reason="linear_halfspace_unreachable_in_box")
    else:
        high = 1.0
        while margin(high) < 0 and high < 1e20:
            high *= 2
        if margin(high) < 0:
            return None, dict(feasible=False, reason="bracket_failure")
        lam = float(brentq(margin, 0, high, xtol=1e-14))
    p = point(lam)
    F0 = 0.5 * np.sum((x - x0) ** 2)
    F1 = 0.5 * np.sum((p - x0) ** 2)
    return p.reshape(shape), dict(
        feasible=True,
        lambda_qp=lam,
        linear_margin=margin(lam),
        F_start=float(F0),
        F_solution=float(F1),
        predicted_F_improvement=float(F0 - F1),
        predicted_relative_F_improvement=(
            float((F0 - F1) / F0) if F0 > 1e-20 else np.nan
        ),
    )


def scores(x0, x, g, h):
    """V is half the squared source displacement. D is the current plane distance."""
    a, b, c = [np.asarray(v, np.float64) for v in (x0, x, g)]
    h = float(h)
    if not all(np.isfinite(v).all() for v in [a, b, c]) or not np.isfinite(h):
        return dict(available=False, V=float("inf"), D=float("inf"), reason="nonfinite")
    ng = float(np.linalg.norm(c))
    gf = np.asarray(g, np.float32)
    ng32 = float(np.sqrt(np.sum(gf * gf, dtype=np.float32), dtype=np.float32))
    D = abs(float(np.float32(h))) / (1e-12 + ng32)
    margin0 = float(h + np.sum(c * (a - b)))
    capacity = float(h + np.sum(c * (np.where(c >= 0, 1.0, 0.0) - b)))
    common = dict(
        D=D,
        gradient_norm=ng,
        margin_at_original=margin0,
        box_max_margin=capacity,
        nearzero_gradient=ng <= 1e-10,
    )
    if capacity < 0:
        return dict(
            common,
            available=False,
            V=float("inf"),
            reason="linear_halfspace_unreachable_in_box",
        )
    if ng == 0:
        return dict(
            common,
            available=True,
            V=0.0,
            reason="zero_gradient_original_feasible",
            linear_margin=h,
            active_box=int(((a <= 0) | (a >= 1)).sum()),
        )
    p, m = linear_box_solution(a, b, c / ng, h / ng)
    if p is None:
        return dict(common, available=False, V=float("inf"), reason=m["reason"])
    return dict(
        common,
        available=True,
        V=energy(p, a),
        reason="original_feasible" if margin0 >= 0 else "active_halfspace",
        linear_margin=float(h + np.sum(c * (p - b))),
        active_box=int(((p <= 1e-12) | (p >= 1 - 1e-12)).sum()),
    )


def choose(current, alt, ss, key):
    """Prefer the incumbent on numerical ties or if both are unavailable."""
    c, a = ss
    if not a["available"]:
        return current
    if not c["available"]:
        return alt
    v, w = c[key], a[key]
    tol = max(1e-10, 1e-6 * max(abs(v), abs(w)))
    return alt if w < v - tol else current
