"""Positions, velocities and accelerations in the order used in OC1."""

import numpy as np

from .clearance import clearance


class Problem:
    """Minimize J(z) subject to Az = b and g(z) ≤ 0."""

    def __init__(self, n, T, start, target, vmax, amax, centers, radii):
        if not isinstance(n, (int, np.integer)) or n < 2 or T <= 0:
            raise ValueError("Choose N ≥ 2 and T > 0.")
        self.n, self.dt = n, T / n
        self.start, self.target = np.asarray(start, float), np.asarray(target, float)
        self.vmax, self.amax = vmax, amax
        self.centers, self.radii = np.asarray(centers, float), np.asarray(radii, float)
        if self.start.shape != (2,) or self.target.shape != (2,) or vmax <= 0 or amax <= 0:
            raise ValueError("Use two coordinates per endpoint and positive speed and acceleration bounds.")
        if self.centers.shape != (self.radii.size, 2) or self.radii.ndim != 1:
            raise ValueError("Supply one two-dimensional center and one radius per disk.")
        if not len(self.radii) or np.any(self.radii <= 0):
            raise ValueError("Supply at least one disk with a positive radius.")
        self.A, self.b = self._equalities()

    def unpack(self, z):
        """Return p, v and a with one row per time point or interval."""
        pv = 2 * (self.n + 1)
        return z[:pv].reshape(-1, 2), z[pv:2*pv].reshape(-1, 2), z[2*pv:].reshape(-1, 2)

    def _equalities(self):
        """Build Az = b for the motion equations and endpoint conditions."""
        n, h = self.n, self.dt
        # First write the equations in one coordinate, then use both coordinates.
        P, V, U = np.split(np.eye(3*n + 2), [n + 1, 2*n + 2])
        A = np.vstack((np.diff(P, axis=0) - h * V[:-1] - 0.5 * h**2 * U,
                       np.diff(V, axis=0) - h * U, P[0], P[-1], V[0], V[-1]))
        b = np.concatenate((np.zeros(4*n), self.start, self.target, np.zeros(4)))
        return np.kron(A, np.eye(2)), b

    def objective(self, z):
        """Return J(z) and its gradient in all three groups of variables."""
        a = self.unpack(z)[2]
        grad = np.zeros_like(z, dtype=float)
        grad[-2*self.n:] = self.dt * a.ravel()
        return 0.5 * self.dt * np.sum(a**2), grad

    def inequalities(self, z):
        """Return g(z) and its Jacobian for speed, acceleration and each disk."""
        p, v, a = self.unpack(z)
        offsets = p[None, :, :] - self.centers[:, None, :]
        disks = self.radii[:, None]**2 - np.sum(offsets**2, axis=2)
        g = np.concatenate((np.sum(v**2, axis=1) - self.vmax**2,
                            np.sum(a**2, axis=1) - self.amax**2, disks.ravel()))

        # Each row has derivatives in just two coordinates of z.
        G = np.zeros((len(g), len(z)))
        ip, iv, ia = self.unpack(np.arange(len(z)))
        G[np.arange(len(v))[:, None], iv] = 2 * v
        G[len(v) + np.arange(len(a))[:, None], ia] = 2 * a
        for j, offset in enumerate(offsets):
            first = len(v) + len(a) + j * len(p)
            G[first + np.arange(len(p))[:, None], ip] = -2 * offset
        return g, G

    def clearance(self, z):
        """Return the smallest signed distance to a disk, including between grid times."""
        return clearance(*self.unpack(z), self.dt, self.centers, self.radii)

    def starting_point(self, name, seed=0):
        """Construct z from piecewise constant accelerations, starting at rest."""
        if self.n % 4:
            raise ValueError("The supplied starting paths require N divisible by four.")
        if name not in ("upper", "lower", "straight", "perturbed"):
            raise ValueError("Choose upper, lower, straight or perturbed.")
        k = np.arange(self.n)
        T = self.n * self.dt
        a = np.where(k[:, None] < self.n // 2, 1., -1.) * 4 * (self.target - self.start) / T**2
        if name != "straight":
            height = -0.6 if name == "lower" else 0.6
            a[:, 1] += 16 * height / T**2 * np.where((k < self.n//4) | (k >= 3*self.n//4), 1., -1.)
        if name == "perturbed":
            a += np.random.default_rng(seed).normal(scale=0.1, size=a.shape)
        v = np.vstack((np.zeros(2), self.dt * np.cumsum(a, axis=0)))
        increments = self.dt * (v[:-1] + v[1:]) / 2
        p = self.start + np.vstack((np.zeros(2), np.cumsum(increments, axis=0)))
        return np.concatenate((p.ravel(), v.ravel(), a.ravel()))
