"""Flying and exact score when the target drifts. This file is the same in Lanca/ and Angelis/.

Targets are simulated tracks Y[t, i]. An aircraft that sees a target detects it at rate lambda, so target i is still
undetected at time t with probability S_i(t) = exp(-sum lambda dt). J is the mean of S over targets and time.

Sensor: (kind, a, b, rate, sigma, turns) with kind 0 rectangle (half width a, half length b along the heading),
1 Gaussian rate inside radius a, 2 constant rate inside radius a. turns = 1 if the camera turns with the aircraft.
"""
import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt, map_coordinates


def bins(Y, box, cs):
    """Sort the targets of every time step into square cells of size cs, so that only nearby targets are visited."""
    x0, y0, x1, y1 = box
    nx, ny = (int(np.ceil((x1 - x0) / cs)), int(np.ceil((y1 - y0) / cs)))
    T, n, _ = Y.shape
    od, st = (np.empty((T, n), np.int32), np.empty((T, nx * ny + 1), np.int32))
    for t in range(T):
        k = np.clip((Y[t, :, 0] - x0) / cs, 0, nx - 1).astype(np.int64) * ny + np.clip((Y[t, :, 1] - y0) / cs, 0,
                ny - 1).astype(np.int64)
        od[t] = np.argsort(k, kind='stable')
        st[t] = np.searchsorted(k[od[t]], np.arange(nx * ny + 1))
    return (od, st, np.array([x0, y0, cs, nx, ny], float))


def batch(Y, box, cs):
    """tracks with their cell lists"""
    return (Y, *bins(Y, box, cs)[:2])


@njit(cache=True, fastmath=True)
def rate(sen, tau, dx, dy, c, s):
    """Rate for a target at (dx, dy) from the aircraft with heading (c, s): value and derivatives by aircraft x, y and heading.
    tau = 0 gives the exact sensor; tau > 0 replaces its edge by a sigmoid."""
    k, a, b, g, sg, rot = sen
    if k == 0:
        if rot == 0:
            c, s = (1.0, 0.0)
        p, q = (c * dx + s * dy, -s * dx + c * dy)
        if tau == 0:
            return (g if abs(p) <= b and abs(q) <= a else 0.0, 0.0, 0.0, 0.0)
        A, B_ = (1 / (1 + np.exp((abs(p) - b) / tau)), 1 / (1 + np.exp((abs(q) - a) / tau)))
        L = g * A * B_
        Lp, Lq = (-L * (1 - A) / tau * np.sign(p), -L * (1 - B_) / tau * np.sign(q))
        return (L, -(Lp * c - Lq * s), -(Lp * s + Lq * c), Lp * q - Lq * p if rot else 0.0)
    d = np.sqrt(dx * dx + dy * dy)
    f = g * (np.exp(-0.5 * (d / sg) ** 2) if k == 1 else 1.0)
    if tau == 0:
        return (f if d <= a else 0.0, 0.0, 0.0, 0.0)
    A = 1 / (1 + np.exp((d - a) / tau))
    L = f * A
    Ld = -L * (1 - A) / tau - (L * d / sg ** 2 if k == 1 else 0.0)
    d = max(d, 1e-12)
    return (L, -Ld * dx / d, -Ld * dy / d, 0.0)


@njit(cache=True)
def follow(W, n, v, dt):
    """Fly a polyline at constant speed: positions, headings, leg number, distance along the leg."""
    Z = np.empty((n, 2))
    th = np.empty((n, 2))
    E = np.empty(n, np.int64)
    U = np.empty(n)
    m = len(W)
    j = 0
    L = 0.0
    l = np.sqrt(((W[1] - W[0]) ** 2).sum())
    for t in range(n):
        s = v * dt * t
        while s > L + l and j < m - 2:
            L += l
            j += 1
            l = np.sqrt(((W[j + 1] - W[j]) ** 2).sum())
        ex, ey = (W[j + 1] - W[j]) / max(l, 1e-12)
        u = s - L
        Z[t, 0], Z[t, 1] = (W[j, 0] + u * ex, W[j, 1] + u * ey)
        th[t, 0], th[t, 1] = (ex, ey)
        E[t] = j
        U[t] = u
    return (Z, th, E, U)


# ---------- flight limits: turn rate, distance to the coast, distance to other aircraft ----------

@njit(cache=True)
def coast_at(D, g, x, y):
    """distance to the coast at (x, y), linear interpolation. g = (x0, y0, h)"""
    a, b = ((x - g[0]) / g[2] - 0.5, (y - g[1]) / g[2] - 0.5)
    a = min(max(a, 0.0), D.shape[0] - 1.001)
    b = min(max(b, 0.0), D.shape[1] - 1.001)
    i, j = (int(a), int(b))
    a -= i
    b -= j
    return (1 - a) * ((1 - b) * D[i, j] + b * D[i, j + 1]) + a * ((1 - b) * D[i + 1, j] + b * D[i + 1, j + 1])


@njit(cache=True)
def safe_turn(x, y, th, want, w, v, dt, R, c, D, g, RC, on, a):
    """The turn closest to `want` after which a full circle at maximum turn rate stays clear of the coast (distance c)
    and of the circles RC reserved by the other aircraft. Every aircraft can therefore always keep circling."""
    want = min(w, max(-w, want))
    if c <= 0:
        return want
    for q in range(43):
        d = want + (1 if q % 2 else -1) * ((q + 1) // 2) * w / 10 if q < 41 else w if q == 41 else -w
        if abs(d) > w * 1.0001:
            continue
        h = th + d
        X, Y = (x + v * dt * np.cos(h), y + v * dt * np.sin(h))
        for sg in (1.0, -1.0) if d >= 0 else (-1.0, 1.0):
            # centre of the circle flown at maximum turn rate
            r = v * dt / 2 / np.sin(w / 2)
            cx, cy = (X - sg * r * np.sin(h + sg * w / 2), Y + sg * r * np.cos(h + sg * w / 2))
            ok = True
            for b in range(len(on)):
                if b != a and on[b] and ((RC[b, 0] - cx) ** 2 + (RC[b,
                        1] - cy) ** 2 < (2 * r + 2 * c) ** 2 * (1 - 1e-09)):
                    ok = False
                    break
            if ok:
                for z in range(16):
                    if coast_at(D, g, cx + r * np.cos(z * np.pi / 8),
                            cy + r * np.sin(z * np.pi / 8)) < c * (1 - 1e-06):
                        ok = False
                        break
            if ok:
                RC[a, 0], RC[a, 1] = (cx, cy)
                return d
    return want


@njit(cache=True)
def first_circle(P, H, w, v, dt, c, D, g, RC, a):
    """reserve the first circle of aircraft a"""
    r = v * dt / 2 / np.sin(w / 2)
    b = -1000000000.0
    for sg in (1.0, -1.0):
        cx, cy = (P[a, 0] - sg * r * np.sin(H[a] + sg * w / 2), P[a, 1] + sg * r * np.cos(H[a] + sg * w / 2))
        q = coast_at(D, g, cx, cy)
        if q > b:
            b = q
            RC[a, 0], RC[a, 1] = (cx, cy)


@njit(cache=True)
def fly_limited(WW, m_, T0, Z0, H0, n, v, dt, R, look, c, D, g):
    """All aircraft together follow their polylines WW[a, :m_[a]] with limited turn rate and safe_turn()."""
    A = len(T0)
    Z = np.empty((A, n, 2))
    C = np.empty((A, n, 2))
    P = Z0.copy()
    H = H0.copy()
    w = v / R * dt
    J = np.zeros(A, np.int64)
    Sg = np.zeros(A)
    RC = np.zeros((A, 2))
    on = np.zeros(A, np.bool_)
    for t in range(T0.max() + n):
        for a in range(A):
            if t == T0[a]:
                on[a] = True
                if c > 0:
                    first_circle(P, H, w, v, dt, c, D, g, RC, a)
            if t >= T0[a] + n:
                on[a] = False
        for a in range(A):
            if not on[a]:
                continue
            W = WW[a]
            m = m_[a]
            x, y = P[a]
            j, s = (J[a], Sg[a])
            Z[a, t - T0[a], 0], Z[a, t - T0[a], 1] = (x, y)
            C[a, t - T0[a], 0], C[a, t - T0[a], 1] = (np.cos(H[a]), np.sin(H[a]))
            l = np.sqrt(((W[j + 1] - W[j]) ** 2).sum())
            bj, bs, bd = (j, s, 1e+30)
            jj, ss, ll, go = (j, s, l, 0.0)
            while go < 3 * v * dt + look:
                e = (W[jj + 1] - W[jj]) / max(ll, 1e-12)
                q = min(ll, max(ss, (x - W[jj, 0]) * e[0] + (y - W[jj, 1]) * e[1]))
                d = (W[jj, 0] + q * e[0] - x) ** 2 + (W[jj, 1] + q * e[1] - y) ** 2
                if d < bd:
                    bd, bj, bs = (d, jj, q)
                go += ll - ss
                if jj >= m - 2:
                    break
                jj += 1
                ss = 0.0
                ll = np.sqrt(((W[jj + 1] - W[jj]) ** 2).sum())
            j, s = (bj, bs)
            J[a] = j
            Sg[a] = s
            l = np.sqrt(((W[j + 1] - W[j]) ** 2).sum())
            jj, r, ll = (j, s + look, l)
            while r > ll and jj < m - 2:
                r -= ll
                jj += 1
                ll = np.sqrt(((W[jj + 1] - W[jj]) ** 2).sum())
            e = (W[jj + 1] - W[jj]) / max(ll, 1e-12)
            f = np.arctan2(W[jj, 1] + r * e[1] - y, W[jj, 0] + r * e[0] - x)
            d = safe_turn(x, y, H[a], (f - H[a] + np.pi) % (2 * np.pi) - np.pi, w, v, dt, R, c, D, g, RC, on, a)
            H[a] += d
            P[a, 0] += v * dt * np.cos(H[a])
            P[a, 1] += v * dt * np.sin(H[a])
    return (Z, C)


class Coast:
    """distance to the coast or to obstacles on a grid; negative on land"""

    def __init__(s, inside, x0, y0, h):
        s.d = (distance_transform_edt(np.pad(inside, 1)) - distance_transform_edt(~np.pad(inside, 1))) * h
        s.o, s.h = (x0 - h, y0 - h), h

    def at(s, P):
        return map_coordinates(s.d, [(P[..., 0] - s.o[0]) / s.h - .5, (P[..., 1] - s.o[1]) / s.h - .5], order=1, mode="nearest")


# ---------- score ----------

@njit(cache=True, fastmath=True)
def undetected(Z, C, T0, Y, od, st, gr, sen, dt):
    """Share of targets still undetected after every time step.
    Z[a, t] positions, C[a, t] = (cos, sin) of the heading, T0[a] first time step of route a."""
    nt, N, A, n = Y.shape[0], Y.shape[1], Z.shape[0], Z.shape[1]
    x0, y0, cs, nx, ny = gr
    nx, ny = int(nx), int(ny)
    R = np.sqrt(sen[1] ** 2 + sen[2] ** 2) if sen[0] == 0 else sen[1]
    S, share, M = np.ones(N), np.empty(nt), float(N)
    for t in range(nt):
        for a in range(A):
            k = t - T0[a]
            if k < 0 or k >= n:
                continue
            zx, zy = Z[a, k]
            for ix in range(max(0, int((zx - R - x0) / cs)), min(nx - 1, int((zx + R - x0) / cs)) + 1):
                for iy in range(max(0, int((zy - R - y0) / cs)), min(ny - 1, int((zy + R - y0) / cs)) + 1):
                    for z in range(st[t, ix * ny + iy], st[t, ix * ny + iy + 1]):
                        i = od[t, z]
                        dx, dy = Y[t, i, 0] - zx, Y[t, i, 1] - zy
                        if dx * dx + dy * dy > R * R or S[i] < 1e-09:
                            continue
                        l = rate(sen, 0.0, dx, dy, C[a, k, 0], C[a, k, 1])[0]
                        if l > 0:
                            s = S[i] * np.exp(-l * dt)
                            M += s - S[i]
                            S[i] = s
        share[t] = M / N
    return share


class Search:
    """One search problem.

    steps, dt      length of the mission in time steps, step length
    box, cs        region and cell size of the target lists
    sen, v, R      sensor, speed, turning radius (0: no limit)
    T0, Z0, H0, n  first time step, start position and heading of every route, and its number of steps
    sdf, clear     Coast and the distance to keep from it (0: no limit)
    """

    def __init__(s, steps, dt, box, cs, sen, v, T0, Z0, H0, n, R=0., sdf=None, clear=0.):
        s.steps, s.dt, s.T, s.box, s.cs, s.v, s.R, s.n, s.sdf, s.clear = steps, dt, steps * dt, box, cs, v, R, n, sdf, clear
        s.sen, s.T0, s.Z0, s.H0 = np.array(sen, float), np.array(T0), np.array(Z0, float), np.array(H0, float)
        s.gr = np.array([box[0], box[1], cs, int(np.ceil((box[2] - box[0]) / cs)), int(np.ceil((box[3] - box[1]) / cs))], float)
        s.pairs = [(i, j) for i in range(len(T0)) for j in range(i) if T0[i] == T0[j]]

    def coast(s):
        return (s.sdf.d, np.array([*s.sdf.o, s.sdf.h], float)) if s.sdf is not None else (np.zeros((2, 2)), np.ones(3))

    def fly(s, Ws):
        """positions and headings when the aircraft fly the polylines Ws within their limits"""
        if s.R > 0:
            WW = np.zeros((len(Ws), max(map(len, Ws)), 2))
            for a, W in enumerate(Ws):
                WW[a, :len(W)] = W
            ahead = max(1.5 * s.v * s.dt, .6 * s.R)
            return fly_limited(WW, np.array([len(W) for W in Ws]), s.T0, s.Z0, s.H0, s.n, s.v, s.dt, s.R, ahead, s.clear, *s.coast())
        o = [follow(W, s.n, s.v, s.dt) for W in Ws]
        return np.stack([a[0] for a in o]), np.stack([a[1] for a in o])

    def curve(s, Z, C, b):
        """exact J on the batch b, and the undetected share over time"""
        c = undetected(Z, C, s.T0, *b, s.gr, s.sen, s.dt)
        return float(c.mean()), c

    def score(s, Z, C, batches):
        return float(np.mean([s.curve(Z, C, b)[0] for b in batches]))

    def feasible(s, Z):
        c = s.clear
        if not c:
            return True
        apart = all(((Z[i] - Z[j]) ** 2).sum(-1).min() >= (1.96 * c) ** 2 for i, j in s.pairs)
        return bool(s.sdf.at(Z).min() >= .98 * c and apart)
