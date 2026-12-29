"""Control: the same greedy route, but its waypoints are moved at random and only improvements are kept."""
import math
import time

import numpy as np
from numba import njit

import greedy

CAP, W = 96, 200.0  # largest number of legs listed per block of points; width in metres of the band around the budget


@njit(cache=True, inline='always')
def hit(zx, zy, ux, uy, L, r2):
    """distance along the leg until a point is within r, or -1"""
    d2 = zx * zx + zy * zy
    if d2 <= r2:
        return 0.0
    if L == 0:
        return -1.0
    q = zx * ux + zy * uy
    disc = r2 - (d2 - q * q)
    if disc < 0 or q < 0:
        return -1.0
    t = q - math.sqrt(disc)
    return t if t <= L else -1.0


@njit(cache=True)
def capsule(ax, ay, bx, by, g, out, th):
    """points seen from the leg a -> b and the distance at which each is first seen"""
    x0, y0, hx, hy, r, fnx, fny = g
    nx, ny = (int(fnx), int(fny))
    L = math.hypot(bx - ax, by - ay)
    ux, uy = ((bx - ax) / L, (by - ay) / L) if L > 0 else (0.0, 0.0)
    r2 = r * r
    m = 0
    lo, hi = (min(ax, bx) - r, max(ax, bx) + r)
    for i in range(max(0, int(math.floor((min(ay, by) - r - y0) / hy))),
            min(ny - 1, int(math.ceil((max(ay, by) + r - y0) / hy))) + 1):
        zy = y0 + i * hy - ay
        a, b = (lo, hi)
        if abs(uy) > 1e-09:
            c = zy * ux / uy
            w = r / abs(uy)
            a = max(a, ax + c - w)
            b = min(b, ax + c + w)
        for j in range(max(0, int(math.floor((a - x0) / hx))), min(nx - 1, int(math.ceil((b - x0) / hx))) + 1):
            t = hit(x0 + j * hx - ax, zy, ux, uy, L, r2)
            if t >= 0:
                out[m] = i * nx + j
                th[m] = t
                m += 1
    return (m, L)


@njit(cache=True)
def bucket(k, idx, m, nx, sub, nbx, cnt, lst, add):
    """add leg k to, or remove it from, the lists of nearby legs"""
    for u in range(m):
        q = idx[u]
        b = q // nx // sub * nbx + q % nx // sub
        if add:
            if cnt[b] and lst[b, cnt[b] - 1] == k:
                continue
            f = False
            for v in range(cnt[b]):
                if lst[b, v] == k:
                    f = True
                    break
            if f:
                continue
            if cnt[b] == CAP:
                return False
            lst[b, cnt[b]] = k
            cnt[b] += 1
        else:
            for v in range(cnt[b]):
                if lst[b, v] == k:
                    cnt[b] -= 1
                    lst[b, v] = lst[b, cnt[b]]
                    break
    return True


@njit(cache=True)
def sums(R, t, M, A, cM, cS, k0):
    """cumulative length, mass and cost of the legs, from leg k0 on"""
    n = len(M)
    for k in range(k0, n):
        L = math.hypot(R[k + 1, 0] - R[k, 0], R[k + 1, 1] - R[k, 1])
        t[k + 1] = t[k] + L
        cM[k + 1] = cM[k] + M[k]
        cS[k + 1] = cS[k] + t[k] * M[k] + A[k]


@njit(cache=True)
def band(R, t, E, D, p, B, g, I, H):
    """points first seen close to the budget, sorted by distance"""
    n = len(t) - 1
    a = 0
    while a < n and t[a + 1] <= B - W:
        a += 1
    b = a
    while b < n and t[b] < B + W:
        b += 1
    T = [0.0]
    e = [0]
    w = [0.0]
    for k in range(a, b):
        m, _ = capsule(R[k, 0], R[k, 1], R[k + 1, 0], R[k + 1, 1], g, I, H)
        for u in range(m):
            q = I[u]
            if E[q] == k:
                T.append(t[k] + D[q])
                e.append(k)
                w.append(p[q])
    T_ = np.array(T)[1:]
    e_ = np.array(e)[1:]
    w_ = np.array(w)[1:]
    o = np.argsort(T_)
    T_ = T_[o]
    e_ = e_[o]
    w_ = w_[o]
    c = np.zeros(len(o) + 1)
    s = c.copy()
    for u in range(len(o)):
        c[u + 1] = c[u] + w_[u]
        s[u + 1] = s[u] + w_[u] * T_[u]
    return (a, b, T_, e_, w_, c, s)


@njit(cache=True)
def random_moves(R, p, g, B, visits, seed):
    """Visit random waypoints; try up to 8 normally distributed moves each and accept the first that lowers the exact J.
    The change of J is computed from the two legs that move; later legs only shift in distance."""
    x0, y0, hx, hy, r, fnx, fny = g
    nx, ny = int(fnx), int(fny)
    N, r2, sub, R, n = nx * ny, r * r, 5, R.copy(), len(R) - 1
    nbx = nx // sub + 1
    nb = nbx * (ny // sub + 1)
    # E, D: first leg that sees a point, distance along it. M, A: mass and cost of the points first seen from a leg.
    E, D, M, A = np.full(N, n + 5, np.int32), np.zeros(N), np.zeros(n), np.zeros(n)
    cM, cS, t = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    cnt, lst = np.zeros(nb, np.int32), np.zeros((nb, CAP), np.int32)
    I, H = np.zeros(N, np.int64), np.zeros(N)
    for k in range(n):
        m, L = capsule(R[k, 0], R[k, 1], R[k + 1, 0], R[k + 1, 1], g, I, H)
        assert bucket(k, I, m, nx, sub, nbx, cnt, lst, True)
        for u in range(m):
            q = I[u]
            if E[q] > k:
                E[q] = k
                D[q] = H[u]
                M[k] += p[q]
                A[k] += p[q] * H[u]
    sums(R, t, M, A, cM, cS, 0)
    a, b, bT, be, bw, bc, bs = band(R, t, E, D, p, B, g, I, H)
    lost, lE, lD = np.zeros(N, np.int64), np.zeros(N, np.int32), np.zeros(N)
    T2, stamp, sid, ptot = np.zeros(N), np.zeros(N, np.int64), 0, p.sum()
    np.random.seed(seed)
    z = np.searchsorted(bT, B, side='right')
    now = cS[a] + bs[z] + B * (ptot - cM[a] - bc[z])
    for _ in range(visits):
        nv = 1
        while nv < n and t[nv - 1] < B:
            nv += 1
        i = 1 + int(np.random.random() * (nv - 1))
        if i >= n:
            break
        ax, ay = R[i - 1]
        bx, by = R[i + 1]
        tp = t[i - 1]
        # points first seen from the two moving legs, and where else they would be seen later
        nl = 0
        for k in (i - 1, i):
            m, L = capsule(R[k, 0], R[k, 1], R[k + 1, 0], R[k + 1, 1], g, I, H)
            for u in range(m):
                q = I[u]
                if E[q] != k:
                    continue
                iy, ix = q // nx, q % nx
                bk = iy // sub * nbx + ix // sub
                nxt, dist = n + 5, 0.0
                X, Y = x0 + ix * hx, y0 + iy * hy
                for v in range(cnt[bk]):
                    z = lst[bk, v]
                    if z > i and z < nxt:
                        Lz = t[z + 1] - t[z]
                        if Lz > 0:
                            ux, uy = (R[z + 1, 0] - R[z, 0]) / Lz, (R[z + 1, 1] - R[z, 1]) / Lz
                        else:
                            ux, uy = 0.0, 0.0
                        h = hit(X - R[z, 0], Y - R[z, 1], ux, uy, Lz, r2)
                        if h >= 0:
                            nxt, dist = z, h
                lost[nl], lE[nl], lD[nl] = q, nxt, dist
                T2[q] = t[nxt] + dist if nxt <= n else 1e18
                nl += 1
        old = t[i + 1] - t[i - 1]
        vx, vy = R[i]
        best, wx, wy = now, vx, vy
        full = i + 1 <= a
        mS = cS[a] - cS[i + 1] if full else 0.0
        mM = cM[a] - cM[i + 1] if full else 0.0
        for _ in range(8):
            sg = 33.0 / 2 ** int(np.random.random() * 4)
            wx, wy = vx + sg * np.random.normal(), vy + sg * np.random.normal()
            L1 = math.hypot(wx - ax, wy - ay)
            L2 = math.hypot(bx - wx, by - wy)
            de = L1 + L2 - old
            if abs(de) >= W:
                continue
            sid += 1
            val = cS[i - 1]
            if full:
                z = np.searchsorted(bT, B - de, side='right')
                val += mS + de * mM + bs[z] + de * bc[z] + B * (ptot - cM[a] - bc[z] + 0.0)
            else:
                rest = ptot - cM[i + 1]
                for u in range(len(bT)):
                    if be[u] > i and bT[u] + de < B:
                        val += bw[u] * (bT[u] + de)
                        rest -= bw[u]
                val += B * rest
            for u in range(nl):
                q = lost[u]
                val += p[q] * min(B, T2[q] + de)
            m, _ = capsule(ax, ay, wx, wy, g, I, H)
            for u in range(m):
                q = I[u]
                if E[q] >= i - 1:
                    stamp[q] = sid
                    fb = min(B, (T2[q] if E[q] <= i else t[E[q]] + D[q] if E[q] <= n else 1e18) + de)
                    h = tp + H[u]
                    if h < fb:
                        val += p[q] * (h - fb)
            m, _ = capsule(wx, wy, bx, by, g, I, H)
            for u in range(m):
                q = I[u]
                if E[q] >= i - 1 and stamp[q] != sid:
                    fb = min(B, (T2[q] if E[q] <= i else t[E[q]] + D[q] if E[q] <= n else 1e18) + de)
                    h = tp + L1 + H[u]
                    if h < fb:
                        val += p[q] * (h - fb)
            if val < best - 1e-10 * B:
                best = val
                break
        if best >= now:
            continue
        # carry out the move
        for u in range(nl):
            q = lost[u]
            k = E[q]
            M[k] -= p[q]
            A[k] -= p[q] * D[q]
            E[q] = lE[u]
            D[q] = lD[u]
            if lE[u] <= n:
                M[lE[u]] += p[q]
                A[lE[u]] += p[q] * lD[u]
        for k in (i - 1, i):
            m, _ = capsule(R[k, 0], R[k, 1], R[k + 1, 0], R[k + 1, 1], g, I, H)
            bucket(k, I, m, nx, sub, nbx, cnt, lst, False)
        R[i, 0], R[i, 1] = wx, wy
        for k in (i - 1, i):
            m, _ = capsule(R[k, 0], R[k, 1], R[k + 1, 0], R[k + 1, 1], g, I, H)
            assert bucket(k, I, m, nx, sub, nbx, cnt, lst, True)
            for u in range(m):
                q = I[u]
                if E[q] > k:
                    if E[q] <= n:
                        M[E[q]] -= p[q]
                        A[E[q]] -= p[q] * D[q]
                    E[q] = k
                    D[q] = H[u]
                    M[k] += p[q]
                    A[k] += p[q] * H[u]
        sums(R, t, M, A, cM, cS, max(0, i - 1))
        a, b, bT, be, bw, bc, bs = band(R, t, E, D, p, B, g, I, H)
        z = np.searchsorted(bT, B, side='right')
        now = cS[a] + bs[z] + B * (ptot - cM[a] - bc[z])
        assert abs(now - best) < 1e-7 * B
    return R, now / B


def improve_fixed(coarse, fine, route, B, seconds, seed=0, first=3., clock=time.process_time):
    """fixed target: `first` seconds on the Scorer `coarse`, the rest on `fine`"""
    R, used = np.asarray(route, float), 0.
    for S, limit in ((coarse, first), (fine, 1e9)):
        along = np.r_[0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))]
        k = min(len(R), int(np.searchsorted(along, 1.3 * B)) + 1)
        Q, tail = R[:k], R[k:]
        ny, nx = S.p.shape
        p, g = S.p.ravel().copy(), np.array([S.x0, S.y0, S.h, S.ph, S.r, nx, ny], float)
        t0, it, best = clock(), 0, (1e9, Q)
        while clock() - t0 < min(limit, seconds - used):
            Q, J = random_moves(Q, p, g, B, 2000, seed * 100003 + it)
            it += 1
            if J < best[0]:
                best = J, Q
        used += clock() - t0
        R = np.vstack([best[1], tail])
    return R, dict(J=best[0], seconds=used)


def plan(p, seconds, seed):
    t0 = time.process_time()
    Q, _ = greedy.start(p, seed)
    return improve_fixed(p.coarse, p.fine, Q, p.budget, seconds - (time.process_time() - t0), seed)[0]
