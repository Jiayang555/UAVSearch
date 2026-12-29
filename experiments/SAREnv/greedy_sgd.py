"""Our method: a greedy route, then gradient descent on all its waypoints at once.

soft_score  smoothed J and its gradient with respect to every waypoint
descend     Adam on the waypoints; keeps the best route by exact J
The map is integrated directly, so no random sampling is needed when the target stands still.
"""
import math
import time

import numpy as np
from numba import njit

import greedy


@njit(cache=True)
def soft_score(R, p, g, B, tau, G, V, S, buf, ib):
    """J*B with the sharp sensor edge replaced by a sigmoid of width tau; writes d(J*B)/dR into G.

    R waypoints, p point masses, g grid (x0, y0, hx, hy, r, nx, ny).
    Forward: S is the probability that a point is still unseen. Backward: V is the expected cost of a point
    from the current leg onward, and gt collects the effect of a longer leg on all later arrival times.
    """
    x0, y0, hx, hy, r, fnx, fny = g
    nx, ny = (int(fnx), int(fny))
    n = len(R) - 1
    m = 0
    off = np.zeros(n + 1, np.int64)
    t = 0.0
    rr = r + 4 * tau
    r2 = r * r
    K = n
    T = np.zeros(n + 1)
    S[:] = 1.0
    V[:] = B
    G[:] = 0.0
    J = 0.0
    # forward pass: legs in flying order
    for k in range(n):
        off[k] = m
        if t >= B:
            K = k
            break
        ax, ay = R[k]
        bx, by = R[k + 1]
        L = math.hypot(bx - ax, by - ay)
        T[k] = t
        if L < 1e-06 and k:
            t += L
            continue
        ux, uy = ((bx - ax) / L, (by - ay) / L) if L > 1e-06 else (1.0, 0.0)
        lo, hi = (min(ax, bx) - rr, max(ax, bx) + rr)
        for i in range(max(0, int(math.floor((min(ay, by) - rr - y0) / hy))),
                min(ny - 1, int(math.ceil((max(ay, by) + rr - y0) / hy))) + 1):
            zy = y0 + i * hy - ay
            a, b = (lo, hi)
            if abs(uy) > 1e-09:
                c = zy * ux / uy
                w = rr / abs(uy)
                a = max(a, ax + c - w)
                b = min(b, ax + c + w)
            for j in range(max(0, int(math.floor((a - x0) / hx))), min(nx - 1, int(math.ceil((b - x0) / hx))) + 1):
                q = i * nx + j
                if p[q] == 0 or S[q] < 1e-06:
                    continue
                zx = x0 + j * hx - ax
                s = zx * ux + zy * uy
                f = min(max(s, 0.0), L)
                dx, dy = (zx - f * ux, zy - f * uy)
                d = math.sqrt(dx * dx + dy * dy)
                if d > rr:
                    continue
                co = 1 / (1 + math.exp((d - r) / tau))
                y2 = (zx - s * ux) ** 2 + (zy - s * uy) ** 2
                wv = math.sqrt(max(r2 - y2, 0.0))
                e = min(max(s - wv, 0.0), L)
                h = t + e
                ib[m] = q
                buf[m, 0] = co
                buf[m, 1] = min(h, B)
                buf[m, 2] = S[q]
                m += 1
                J += p[q] * S[q] * co * min(h, B)
                S[q] *= 1 - co
        t += L
    if K < n:
        off[K:] = m
    else:
        off[n] = m
    for q in range(len(p)):
        if p[q] > 0:
            J += p[q] * S[q] * B
    # backward pass: legs in reverse order
    gt = 0.0
    for k in range(K - 1, -1, -1):
        ax, ay = R[k]
        bx, by = R[k + 1]
        L = math.hypot(bx - ax, by - ay)
        ux, uy = ((bx - ax) / L, (by - ay) / L) if L > 1e-06 else (0.0, 0.0)
        gl = gt
        mine = 0.0
        for z in range(off[k + 1] - 1, off[k] - 1, -1):
            q = ib[z]
            co, h, s0 = buf[z]
            w = p[q] * s0
            dc = w * (h - V[q])
            V[q] = co * h + (1 - co) * V[q]
            zx = x0 + q % nx * hx - ax
            zy = y0 + q // nx * hy - ay
            s = zx * ux + zy * uy
            f = min(max(s, 0.0), L)
            dx, dy = (zx - f * ux, zy - f * uy)
            d = math.sqrt(dx * dx + dy * dy)
            if d > 1e-09 and L > 1e-06:
                # effect of the distance to the leg on the chance of seeing the point
                k_ = dc * co * (1 - co) / tau / d
                v = f / L
                G[k, 0] += k_ * (1 - v) * dx
                G[k, 1] += k_ * (1 - v) * dy
                G[k + 1, 0] += k_ * v * dx
                G[k + 1, 1] += k_ * v * dy
            if h < B:
                # effect of the waypoints on the arrival distance
                dh = w * co
                mine += dh
                mx, my = (zx - s * ux, zy - s * uy)
                y2 = mx * mx + my * my
                wv = math.sqrt(max(r2 - y2, 0.0))
                e = s - wv
                if L > 1e-06 and e >= L:
                    gl += dh
                elif L > 1e-06 and e > 0:
                    u = s / L
                    G[k, 0] += dh * (-ux - mx / L)
                    G[k, 1] += dh * (-uy - my / L)
                    G[k + 1, 0] += dh * mx / L
                    G[k + 1, 1] += dh * my / L
                    if y2 < r2:
                        q_ = -dh / max(wv, 0.3 * r)
                        G[k, 0] += q_ * (1 - u) * mx
                        G[k, 1] += q_ * (1 - u) * my
                        G[k + 1, 0] += q_ * u * mx
                        G[k + 1, 1] += q_ * u * my
        # a longer leg delays everything after it
        G[k, 0] -= gl * ux
        G[k, 1] -= gl * uy
        G[k + 1, 0] += gl * ux
        G[k + 1, 1] += gl * uy
        gt += mine
    return J


def descend(coarse, fine, route, B, seconds, step=10., tau0=3., tau1=1., every=20, clock=time.process_time):
    """Adam on all waypoints for a given processor time. The gradient uses the Scorer `coarse`; every `every` steps the
    exact J on `fine` decides which route is kept. Step length and sigmoid width shrink over the run."""
    R = np.asarray(route, float)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))]
    k = min(len(R), int(np.searchsorted(along, 1.3 * B)) + 1)  # waypoints far beyond the budget do not matter
    R, tail = R[:k].copy(), R[k:]
    ny, nx = coarse.p.shape
    p = coarse.p.ravel().copy()
    grid = np.array([coarse.x0, coarse.y0, coarse.h, coarse.ph, coarse.r, nx, ny], float)
    size = 600 * len(R) + int(2 * 1.3 * B / coarse.h * 25)
    G, V, S, buf, ib = np.zeros_like(R), np.zeros(len(p)), np.zeros(len(p)), np.zeros((size, 3)), np.zeros(size, np.int64)
    m, v, it = np.zeros_like(R), np.zeros_like(R), 0
    t0 = clock()
    best = fine.score(R, B)[0], R.copy()
    while clock() - t0 < seconds:
        f = min(1., (clock() - t0) / seconds)
        soft_score(R, p, grid, B, tau0 * (tau1 / tau0) ** f, G, V, S, buf, ib)
        G[0] = 0  # the start is fixed
        it += 1
        m = .9 * m + .1 * G
        v = .999 * v + .001 * G * G
        R -= step * (1 - .9 * f) * (m / (1 - .9**it)) / (np.sqrt(v / (1 - .999**it)) + 1e-12 * B)
        if it % every == 0:
            j = fine.score(R, B)[0]
            if j < best[0]:
                best = j, R.copy()
    return np.vstack([best[1], tail]), dict(J=best[0], steps=it, seconds=clock() - t0)


def plan(p, seconds, seed, rule=greedy.route):
    t0 = time.process_time()
    Q, _ = greedy.start(p, seed, rule)
    return descend(p.coarse, p.fine, Q, p.budget, seconds - (time.process_time() - t0))[0]
