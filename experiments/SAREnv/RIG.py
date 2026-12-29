"""Appendix: greedy with a short lookahead (RIG). It tries the 8 best next cells and follows the greedy rule for 20 steps from each."""
import numpy as np
from numba import njit

import greedy
from greedy import AHEAD, sweep, topk


@njit(cache=True)
def choose_route(P, sx, sy, B, K, H, commit):
    """Ratio-greedy route with lookahead. For each of the K best next cells, follow the greedy rule for H steps and take the
    beginning of the plan with the most probability per distance. K = H = 1 is the plain ratio-greedy rule."""
    R = P.copy()
    pmax = R.max()
    x, y, s = (sx, sy, 0.0)
    path = [(sx, sy)]
    oi = np.zeros(K + 1, np.int64)
    oj = oi.copy()
    os_ = np.zeros(K + 1)
    ti = np.zeros(1, np.int64)
    tj = ti.copy()
    ts = np.zeros(1)
    undo = np.zeros((R.size + 5, 3))
    U2 = np.zeros((R.size + 5, 3))
    seq = np.zeros((H, 2))
    best = np.zeros((H, 2))
    left = R.sum()
    steps = 0
    i0, j0 = (int(round(x)), int(round(y)))
    if 0 <= i0 < R.shape[0] and 0 <= j0 < R.shape[1]:
        left -= R[i0, j0]
        R[i0, j0] = 0
    while s < B and left > 1e-09:
        c = topk(R, x, y, pmax, K, oi, oj, os_)
        if c == 0:
            break
        bv, bl = (-1.0, 0)
        for q in range(c):
            nu = 0
            px, py = (x, y)
            g = 0.0
            T = 0.0
            tx, ty = (float(oi[q]), float(oj[q]))
            for h in range(H):
                L, m, mt, nu = sweep(R, px, py, tx, ty, T, undo, nu)
                T += L
                g += m
                px, py = (tx, ty)
                seq[h, 0] = tx
                seq[h, 1] = ty
                if g / T > bv:
                    bv = g / T
                    bl = h + 1
                    best[:h + 1] = seq[:h + 1]
                if h + 1 < H:
                    if topk(R, px, py, pmax, 1, ti, tj, ts) == 0:
                        break
                    tx, ty = (float(ti[0]), float(tj[0]))
            for u in range(nu):
                R[int(undo[u, 0]), int(undo[u, 1])] = undo[u, 2]
        for h in range(bl if commit else 1):
            L, m, mt, _ = sweep(R, x, y, best[h, 0], best[h, 1], s, U2, 0)
            s += L
            left -= m
            x, y = (best[h, 0], best[h, 1])
            path.append((x, y))
        steps += 1
    return (np.array(path), steps)


def route(p):
    return choose_route(p.P, p.x, p.y, AHEAD * p.budget / p.g, 8, 20, 1)[0]


def plan(p, seconds, seed):
    return greedy.plan(p, seconds, seed, route)
