"""HEDAC of Lanca et al. (arXiv:2503.11235), written from the paper; the authors' code is not public.

The probability m of undetected targets makes a potential u with  alpha * laplace(u) - u + m = 0  and no flux through the coast.
Every aircraft always turns towards the gradient of u, within its turn limit and clear of the coast and the other aircraft.
Differences from the paper: m comes from simulated tracks instead of a transport equation, and u is solved on a square grid.
"""
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu

from score import batch, first_circle, rate, safe_turn

ALPHA = dict(cavity=5e-2, unije=1e5)  # m^2, Table I of the paper. MH370 is not in the paper, so only the published routes are used there
CELL = dict(cavity=.01, unije=100.)
MARGIN = 1.03  # keep 3% more distance than required, because clearances are checked at a few points only


class Potential:
    def __init__(s, search, h, alpha):
        x0, y0, x1, y1 = search.box
        s.x0, s.y0, s.h, s.nx, s.ny = x0, y0, h, int(np.ceil((x1 - x0) / h - 1e-9)), int(np.ceil((y1 - y0) / h - 1e-9))
        g = np.stack(np.meshgrid(x0 + h * (np.arange(s.nx) + .5), y0 + h * (np.arange(s.ny) + .5), indexing="ij"), -1)
        s.water = search.sdf.at(g) > 0 if search.sdf is not None else np.ones(g.shape[:2], bool)
        k = np.full(s.water.shape, -1)
        k[s.water] = np.arange(s.water.sum())
        a = np.concatenate([k[1:].ravel(), k[:, 1:].ravel()])
        b = np.concatenate([k[:-1].ravel(), k[:, :-1].ravel()])
        a, b = a[(a >= 0) & (b >= 0)], b[(a >= 0) & (b >= 0)]  # neighbours that are both water
        n, one = s.water.sum(), np.ones(len(a))
        W = coo_matrix((np.r_[one, one], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsc()
        D = coo_matrix((np.asarray(W.sum(0)).ravel(), (range(n), range(n))), (n, n))
        s.lu = splu((eye(n) + alpha / h**2 * (D - W)).tocsc())

    def solve(s, X, w):
        """gradient of u on the grid for targets X with weights w"""
        i, j = ((X[:, a] - o) / s.h for a, o in ((0, s.x0), (1, s.y0)))
        k = np.clip(i, 0, s.nx - 1).astype(int) * s.ny + np.clip(j, 0, s.ny - 1).astype(int)
        m = np.bincount(k, w, s.nx * s.ny).reshape(s.nx, s.ny)
        u = np.zeros(m.shape)
        u[s.water] = s.lu.solve(m[s.water])
        d = []
        for ax in (0, 1):  # differences across cells of water only
            f = np.diff(u, axis=ax) * (np.diff(s.water.astype(int), axis=ax) == 0) * (s.water[1:] if ax == 0 else s.water[:, 1:])
            pad = [(0, 0), (0, 0)]
            pad[ax] = (1, 1)
            f = np.pad(f, pad)
            d.append(f[1:] + f[:-1] if ax == 0 else f[:, 1:] + f[:, :-1])
        return d


@njit(cache=True)
def move(P, H, on, G0, G1, grid, w, v, dt, R, c, D, g, RC):
    """turn every active aircraft towards the gradient, then one step forward"""
    x0, y0, h = grid
    for a in range(len(P)):
        if not on[a]:
            continue
        p, q = (P[a, 0] - x0) / h - .5, (P[a, 1] - y0) / h - .5
        p, q = min(max(p, 0.), G0.shape[0] - 1.001), min(max(q, 0.), G0.shape[1] - 1.001)
        i, j = int(p), int(q)
        p -= i
        q -= j
        gx, gy = [(1 - p) * ((1 - q) * G[i, j] + q * G[i, j + 1]) + p * ((1 - q) * G[i + 1, j] + q * G[i + 1, j + 1]) for G in (G0, G1)]
        f = np.arctan2(gy, gx) - H[a] if gx != 0 or gy != 0 else 0.
        H[a] += safe_turn(P[a, 0], P[a, 1], H[a], (f + np.pi) % (2 * np.pi) - np.pi, w, v, dt, R, c, D, g, RC, on, a)
        P[a, 0] += v * dt * np.cos(H[a])
        P[a, 1] += v * dt * np.sin(H[a])


@njit(cache=True)
def sense(S, X, x, y, c, s, sen, dt):
    """lower the weight of the targets in view"""
    r2 = sen[1]**2 + (sen[2]**2 if sen[0] == 0 else 0.)
    for i in range(len(X)):
        dx, dy = X[i, 0] - x, X[i, 1] - y
        if dx * dx + dy * dy <= r2:
            S[i] *= np.exp(-dt * rate(sen, 0., dx, dy, c, s)[0])


def fly(s, Y, h, alpha):
    U, A = Potential(s, h, alpha), len(s.T0)
    Z, C = np.empty((A, s.n, 2)), np.empty((A, s.n, 2))
    P, H, S, RC = s.Z0.copy(), s.H0.copy(), np.ones(Y.shape[1]), np.zeros((A, 2))
    c, w, grid, coast = MARGIN * s.clear, s.v / s.R * s.dt if s.R > 0 else 1e9, (U.x0, U.y0, U.h), s.coast()
    for t in range(s.steps):
        on = (t >= s.T0) & (t < s.T0 + s.n)
        if not on.any():
            continue
        X = np.asarray(Y[t], float)
        for a in np.flatnonzero(on):
            if t == s.T0[a] and s.clear:
                first_circle(P, H, w, s.v, s.dt, c, *coast, RC, a)
            Z[a, t - s.T0[a]], C[a, t - s.T0[a]] = P[a], (np.cos(H[a]), np.sin(H[a]))
            sense(S, X, *P[a], np.cos(H[a]), np.sin(H[a]), s.sen, s.dt)
        move(P, H, on, *U.solve(X, S), grid, w, s.v, s.dt, s.R, c, *coast, RC)
    return Z, C


def plan(p, seconds, seed):
    s = p.search
    Y = np.concatenate([np.array(b[0]) for b in p.plan[:4]], 1)
    return fly(s, Y, CELL[p.case], ALPHA[p.case])
