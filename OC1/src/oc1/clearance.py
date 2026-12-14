"""Distance from the piecewise quadratic path to the obstacles."""

import numpy as np


def clearance(p, v, a, dt, centers, radii):
    """Return min over t and j of ‖p(t) − cⱼ‖ − Rⱼ. A negative value means entry."""
    minimum = np.min(np.linalg.norm(p[-1] - centers, axis=1) - radii)
    for center, radius in zip(centers, radii):
        for x, u, b in zip(p[:-1] - center, v[:-1], a):
            # At an interior minimum, (x + τu + τ²b/2) · (u + τb) = 0.
            roots = np.roots([0.5 * (b @ b), 1.5 * (u @ b), u @ u + x @ b, x @ u])
            times = [0., dt]
            times.extend(t.real for t in roots if abs(t.imag) < 1e-8 and 0 < t.real < dt)
            for t in times:
                minimum = min(minimum, np.linalg.norm(x + t * u + 0.5 * t**2 * b) - radius)
    return float(minimum)
