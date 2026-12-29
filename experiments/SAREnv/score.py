"""Exact score of a route when the target stands still and the camera sees a circle.

J is the mean travelled distance until the target is seen, divided by the budget B (never seen counts as B).
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def first_hit(path, x0, y0, h, ny, nx, r, B, hy=0.0):
    """Distance travelled when each grid point (x0 + j h, y0 + i hy) is first within r of the path; inf if never. Cut at B."""
    T = np.full((ny, nx), np.inf)
    r2 = r * r
    if hy == 0.0:
        hy = h
    s = 0.0
    n = len(path)
    for k in range(max(n - 1, 1)):
        ax, ay = path[k]
        bx, by = path[min(k + 1, n - 1)]
        L = math.hypot(bx - ax, by - ay)
        if L > 0:
            ux, uy = ((bx - ax) / L, (by - ay) / L)
        else:
            ux, uy = (0.0, 0.0)
        Lc = min(L, B - s)
        if Lc < 0:
            break
        ex, ey = (ax + ux * Lc, ay + uy * Lc)
        c0 = max(0, int(math.floor((min(ax, ex) - r - x0) / h)))
        c1 = min(nx - 1, int(math.ceil((max(ax, ex) + r - x0) / h)))
        r0 = max(0, int(math.floor((min(ay, ey) - r - y0) / hy)))
        r1 = min(ny - 1, int(math.ceil((max(ay, ey) + r - y0) / hy)))
        for i in range(r0, r1 + 1):
            zy = y0 + i * hy - ay
            for j in range(c0, c1 + 1):
                if T[i, j] <= s:
                    continue
                zx = x0 + j * h - ax
                d2 = zx * zx + zy * zy
                if d2 <= r2:
                    t = 0.0
                elif L == 0:
                    continue
                else:
                    q = zx * ux + zy * uy
                    disc = r2 - (d2 - q * q)
                    if disc < 0 or q < 0:
                        continue
                    t = q - math.sqrt(disc)
                    if t > Lc:
                        continue
                if s + t < T[i, j]:
                    T[i, j] = s + t
        s += L
        if s > B:
            break
    return T


class Scorer:
    """The map has constant density in each cell; every cell is split into m x m integration points. Total mass is 1."""

    def __init__(self, heat, bounds, r, m=5):
        ny, nx = heat.shape
        self.r = r
        self.p = np.repeat(np.repeat(heat / heat.sum(), m, 0), m, 1) / m**2
        self.h = (bounds[2] - bounds[0]) / nx / m
        self.ph = (bounds[3] - bounds[1]) / ny / m
        self.x0 = bounds[0] + self.h / 2
        self.y0 = bounds[1] + self.ph / 2

    def hits(self, path, B):
        return first_hit(np.asarray(path, float), self.x0, self.y0, self.h, *self.p.shape, self.r, B, self.ph)

    def score(self, path, B):
        """J and the share of the probability seen within the budget"""
        T = self.hits(path, B)
        return float((self.p * np.minimum(T, B)).sum()) / B, float(self.p[T <= B].sum())
