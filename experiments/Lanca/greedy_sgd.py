"""Our method: a greedy route, then stochastic gradient descent on all its waypoints at once.
This file is the same in Lanca/ and Angelis/.

simulate      smoothed J, and its gradient with respect to every aircraft position
to_waypoints  chain rule from positions to waypoints, including later arrival times
gradient      both together for one batch of simulated targets
descend       Adam on the waypoints with a new batch at every step; keeps the best route by exact J
"""
import time

import numpy as np
from numba import njit

import greedy
from score import follow, rate


@njit(cache=True, fastmath=True)
def simulate(Z, C, T0, Y, od, st, gr, sen, tau, dt, S, EI, EF, gz, gt):
    """Mean undetected time, its curve over time, and the number of detections stored.

    Z[a, t] positions, C[a, t] = (cos, sin) of the heading, T0[a] first time step of route a. S is overwritten.
    With tau > 0 the gradient by position (gz) and heading (gt) is written as well.
    """
    nt, N = (Y.shape[0], Y.shape[1])
    A, n = (Z.shape[0], Z.shape[1])
    x0, y0, cs, nx, ny = gr
    nx = int(nx)
    ny = int(ny)
    q = 0
    tot = 0.0
    R = (np.sqrt(sen[1] ** 2 + sen[2] ** 2) if sen[0] == 0 else sen[1]) + 8 * tau
    cur = np.empty(nt)
    M = S.sum()
    # forward pass: S after every time step
    for t in range(nt):
        for a in range(A):
            k = t - T0[a]
            if k < 0 or k >= n or np.isnan(Z[a, k, 0]):
                continue
            zx, zy = Z[a, k]
            for ix in range(max(0, int((zx - R - x0) / cs)), min(nx - 1, int((zx + R - x0) / cs)) + 1):
                for iy in range(max(0, int((zy - R - y0) / cs)), min(ny - 1, int((zy + R - y0) / cs)) + 1):
                    for z in range(st[t, ix * ny + iy], st[t, ix * ny + iy + 1]):
                        i = od[t, z]
                        if S[i] < 1e-09:
                            continue
                        dx, dy = (Y[t, i, 0] - zx, Y[t, i, 1] - zy)
                        if dx * dx + dy * dy > R * R:
                            continue
                        l, a1, a2, a3 = rate(sen, tau, dx, dy, C[a, k, 0], C[a, k, 1])
                        if l <= sen[3] * 1e-07:
                            continue
                        s = S[i] * np.exp(-l * dt)
                        M += s - S[i]
                        S[i] = s
                        if tau > 0:
                            if q >= len(EI):
                                return (-1.0, cur, q)
                            EI[q, 0], EI[q, 1], EI[q, 2], EI[q, 3] = (i, t, a, k)
                            EF[q, 0], EF[q, 1], EF[q, 2], EF[q, 3] = (s, a1, a2, a3)
                            q += 1
        cur[t] = M / N
        tot += M * dt
    if tau > 0:
        gz[:] = 0.0
        gt[:] = 0.0
        # backward pass: acc is the undetected time still to come, so early detection of long-lived targets counts most
        acc = np.zeros(N)
        nx_ = np.full(N, nt)
        for e in range(q - 1, -1, -1):
            i, t, a, k = EI[e]
            acc[i] += EF[e, 0] * (nx_[i] - t) * dt
            nx_[i] = t
            g = -dt * acc[i] / N
            gz[a, k, 0] += g * EF[e, 1]
            gz[a, k, 1] += g * EF[e, 2]
            gt[a, k] += g * EF[e, 3]
    return (tot / N, cur, q)


@njit(cache=True)
def to_waypoints(W, C, E, U, gz, gt, G, tm=1.0):
    """Chain rule from positions to waypoints of W; the result is added to G. A longer leg shifts all later positions."""
    m = len(W)
    gL = np.zeros(m)
    for t in range(len(E)):
        j, u, ex, ey, x, y, h = (E[t], U[t], C[t, 0], C[t, 1], gz[t, 0], gz[t, 1], gt[t])
        l = max(1e-09, np.sqrt(((W[j + 1] - W[j]) ** 2).sum()))
        d = x * ex + y * ey
        px, py = (x - d * ex, y - d * ey)
        ax, ay = (u / l * px - h * ey / l, u / l * py + h * ex / l)
        G[j, 0] += x - ax
        G[j, 1] += y - ay
        G[j + 1, 0] += ax
        G[j + 1, 1] += ay
        gL[j] -= d * tm
    c = 0.0
    for j in range(m - 2, -1, -1):
        D = W[j + 1] - W[j]
        e = D / max(1e-09, np.sqrt((D ** 2).sum()))
        G[j + 1] += c * e
        G[j] -= c * e
        c += gL[j]


@njit(cache=True)
def turn_penalty(W, R, c, th0, G):
    """penalty on turns that are too tight for radius R; its gradient is added to G. th0 is the initial heading"""
    if R <= 0:
        return 0.0
    v = 0.0
    pe = np.array([np.cos(th0), np.sin(th0)])
    pl = 1000000000.0
    for j in range(len(W) - 1):
        D = W[j + 1] - W[j]
        l = max(1e-09, np.sqrt((D ** 2).sum()))
        e = D / l
        f = np.arctan2(pe[0] * e[1] - pe[1] * e[0], pe @ e)
        lim = 0.5 * (min(l, pl) + l) / R
        x = abs(f) - lim
        if x > 0:
            v += c * x * x
            g = 2 * c * x * np.sign(f)
            p = np.array([-e[1], e[0]]) * g / l
            G[j + 1] += p
            G[j] -= p
            if j > 0:
                p = np.array([-pe[1], pe[0]]) * g / pl
                G[j] -= p
                G[j - 1] += p
        pe = e
        pl = l
    return v


def clearance_gradient(s, Z, kp):
    """gradient of a quadratic penalty for flying close to the coast or to another aircraft"""
    g, c, e = np.zeros_like(Z), s.clear, s.sdf.h
    k = kp * s.T / Z.shape[0] / Z.shape[1]
    x = np.maximum(0, 1.6 * c - s.sdf.at(Z)) / c
    i = x > 0
    for a in (0, 1):
        E = np.zeros(2)
        E[a] = e
        g[..., a][i] -= 2 * k * x[i] / c * (s.sdf.at(Z[i] + E) - s.sdf.at(Z[i] - E)) / 2 / e
    for i, j in s.pairs:
        D = Z[i] - Z[j]
        r = np.sqrt((D ** 2).sum(-1))
        x = np.maximum(0, 2.6 * c - r) / c
        h = x > 0
        if h.any():
            q = (2 * k * x[h] / c / np.maximum(r[h], 1e-9))[:, None] * D[h]
            g[i][h] -= q
            g[j][h] += q
    return g


def gradient(s, Ws, tau, b, kc=1e-3, kp=50.):
    """smoothed J on the batch b (plus the turn penalty) and its gradient by the waypoints of every route"""
    o = [follow(W, s.n, s.v, s.dt) for W in Ws]
    Z, C = np.stack([a[0] for a in o]), np.stack([a[1] for a in o])
    if not hasattr(s, "EI"):  # list of detections, enlarged when needed
        s.EI, s.EF = np.empty((1 << 16, 4), np.int32), np.empty((1 << 16, 4))
    gz, gt = np.zeros_like(Z), np.zeros(Z.shape[:2])
    while True:
        j, _, _ = simulate(Z, C, s.T0, *b, s.gr, s.sen, tau, s.dt, np.ones(b[0].shape[1]), s.EI, s.EF, gz, gt)
        if j >= 0:
            break
        s.EI, s.EF = np.empty((2 * len(s.EI), 4), np.int32), np.empty((2 * len(s.EF), 4))  # more detections than expected
    g2 = clearance_gradient(s, Z, kp) if s.clear else np.zeros_like(gz)
    j, Gs, none = j / s.T, [], np.zeros(Z.shape[1])
    for a, W in enumerate(Ws):
        G = np.zeros_like(W)
        to_waypoints(W, C[a], o[a][2], o[a][3], gz[a], gt[a], G)
        to_waypoints(W, C[a], o[a][2], o[a][3], g2[a], none, G, 0.)
        G /= s.T
        j += turn_penalty(W, s.R, kc, s.H0[a], G)
        Gs.append(G)
    return j, Gs


def descend(s, W0, seconds, plan, val, step=(.3, .03), tau=(.3, .1), kc=1e-3, kp=50., every=25):
    """Adam on all waypoints for a given processor time, with a different batch of `plan` at every step.
    Every `every` steps the routes are flown and scored exactly on `val`, and the best flown routes are kept.
    Step length and sigmoid width (first and last value) are in units of the sensor size."""
    u, Ws = s.sen[1], [W.copy() for W in W0]
    m, v = [np.zeros_like(W) for W in Ws], [np.zeros(len(W)) for W in Ws]
    best, kept, k, t0 = 9., None, 0, time.process_time()
    while True:
        f = (time.process_time() - t0) / seconds
        if k % every == 0 or f >= 1:
            Z, C = s.fly(Ws)
            j = s.score(Z, C, val) if s.feasible(Z) else 9.
            if j < best:
                best, kept = j, (Z, C)
        if f >= 1:
            break
        _, G = gradient(s, Ws, u * (tau[0] + (tau[1] - tau[0]) * f), plan[k % len(plan)], kc, kp)
        k += 1
        lr = u * (step[0] + (step[1] - step[0]) * f)
        for W, g, p, q in zip(Ws, G, m, v):
            g[0] = 0  # the start is fixed
            p += (1 - .9) * (g - p)
            q += .01 * ((g ** 2).sum(1) - q)
            W -= lr * (p / (1 - .9 ** k)) / (np.sqrt(q / (1 - .99 ** k)) + 1e-14)[:, None]
    return kept or s.fly(Ws), dict(J=best, steps=k)


def plan(p, seconds, seed):
    Z, _ = greedy.plan(p, seconds, seed)
    return descend(p.search, greedy.thin(Z, p.stride), seconds, p.plan, p.val)[0]
