"""Greedy: always fly to the place with the largest probability / distance, then improve the visiting order.

route          the greedy rule on a grid whose cells are as wide as the view
improve_order  iterated local search on the order of the cells
"""
import math
import time

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

AHEAD, ROUNDS = 1.3, 2000  # plan 30% beyond the budget; rounds of local search before the waypoints are moved
SEG = np.array([1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144])


# ---------- the greedy rule; coordinates in cells ----------

@njit(cache=True)
def sweep(R, x, y, tx, ty, s0, undo, nu):
    """Fly straight from (x, y) to (tx, ty) and collect the probability R of the cells on the way.
    Returns length, mass, mass * arrival distance, and the number of cells stored in undo."""
    L = math.hypot(tx - x, ty - y)
    n = max(1, int(math.ceil(L * 2)))
    m = 0.0
    mt = 0.0
    for k in range(1, n + 1):
        f = k / n
        i = int(round(x + f * (tx - x)))
        j = int(round(y + f * (ty - y)))
        if 0 <= i < R.shape[0] and 0 <= j < R.shape[1] and (R[i, j] > 0):
            v = R[i, j]
            undo[nu, 0] = i
            undo[nu, 1] = j
            undo[nu, 2] = v
            nu += 1
            m += v
            mt += v * (s0 + f * L)
            R[i, j] = 0
    return (L, m, mt, nu)


@njit(cache=True)
def topk(R, x, y, pmax, k, outi, outj, outs):
    """the k cells with the largest probability / distance"""
    ci, cj = (int(round(x)), int(round(y)))
    nx, ny = R.shape
    c = 0
    Rm = max(nx, ny) + 2
    for q in range(k):
        outs[q] = -1.0
    for rad in range(0, Rm):
        if c >= k and pmax / max(rad - 0.5, 0.3) < outs[k - 1]:
            break
        for i in range(max(0, ci - rad), min(nx - 1, ci + rad) + 1):
            st = 1 if abs(i - ci) == rad else max(1, 2 * rad)
            j = cj - rad
            while j <= cj + rad:
                if 0 <= j < ny and R[i, j] > 0:
                    d = math.hypot(i - x, j - y)
                    v = R[i, j] / max(d, 1e-06)
                    if v > outs[k - 1]:
                        q = k - 1
                        while q > 0 and outs[q - 1] < v:
                            outs[q] = outs[q - 1]
                            outi[q] = outi[q - 1]
                            outj[q] = outj[q - 1]
                            q -= 1
                        outs[q] = v
                        outi[q] = i
                        outj[q] = j
                        c = min(k, c + 1)
                j += st
    return c


@njit(cache=True)
def ratio_greedy(P, x, y, B):
    """fly to the cell with the largest probability / distance and collect the cells on the way, until length B"""
    R = P.copy()
    pmax, left, s, path = R.max(), R.sum(), 0.0, [(x, y)]
    i, j, value, seen = np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1), np.zeros((R.size + 5, 3))
    a, b = int(round(x)), int(round(y))
    if 0 <= a < R.shape[0] and 0 <= b < R.shape[1]:
        left -= R[a, b]
        R[a, b] = 0
    while s < B and left > 1e-09:
        if topk(R, x, y, pmax, 1, i, j, value) == 0:
            break
        L, m, _, _ = sweep(R, x, y, float(i[0]), float(j[0]), s, seen, 0)
        s += L
        left -= m
        x, y = float(i[0]), float(j[0])
        path.append((x, y))
    return np.array(path)


def route(p):
    return ratio_greedy(p.P, p.x, p.y, AHEAD * p.budget / p.g)


# ---------- visiting order ----------

@njit(cache=True)
def visit_order(P, Q, ID):
    """cells in the order in which the route Q first passes them, and the distance flown until then"""
    R = P.copy()
    U = np.zeros((R.size + 5, 3))
    o = np.zeros(R.size + 1, np.int64)
    t = np.zeros(R.size + 1)
    n = 1
    s = 0.0
    R[int(round(Q[0, 0])), int(round(Q[0, 1]))] = 0
    for k in range(1, len(Q)):
        L, _, _, nu = sweep(R, Q[k - 1, 0], Q[k - 1, 1], Q[k, 0], Q[k, 1], s, U, 0)
        for u in range(nu):
            o[n] = ID[int(U[u, 0]), int(U[u, 1])]
            t[n] = s + L * (u + 1) / nu
            n += 1
        s += L
    return (o[:n], t[:n])


@njit(cache=True)
def prefix(o, X, w, t, W, S):
    """arrival distances t, cumulative weights W and weighted distances S of the order o"""
    n = len(o)
    t[0] = 0
    for k in range(n):
        if k:
            t[k] = t[k - 1] + math.hypot(X[o[k], 0] - X[o[k - 1], 0], X[o[k], 1] - X[o[k - 1], 1])
        W[k + 1] = W[k] + w[o[k]]
        S[k + 1] = S[k] + w[o[k]] * t[k]
    return S[n]


@njit(cache=True)
def gap(X, a, b):
    return math.hypot(X[a, 0] - X[b, 0], X[a, 1] - X[b, 1])


@njit(cache=True)
def append(o, X, t, W, S, T, last, i, j, rev):
    """cost of appending the cells i..j (reversed if rev) after `last` at distance T"""
    if i > j:
        return (0.0, T, last)
    w = W[j + 1] - W[i]
    q = S[j + 1] - S[i]
    if rev:
        T0 = T + gap(X, last, o[j])
        return ((T0 + t[j]) * w - q, T0 + t[j] - t[i], o[i])
    T0 = T + gap(X, last, o[i])
    return (q + (T0 - t[i]) * w, T0 + t[j] - t[i], o[j])


@njit(cache=True)
def reverse(o, i, j):
    while i < j:
        o[i], o[j] = (o[j], o[i])
        i += 1
        j -= 1


@njit(cache=True)
def local_search(o, X, w, nb, pos, act, t, W, S, cost, stop_moves):
    """local search on the visiting order: reverse a stretch, or move a stretch next to a nearby cell"""
    n = len(o)
    moves = 0
    while True:
        a = -1
        while act[0] > 0:
            a = act[act[0]]
            act[0] -= 1
            act[n + 1 + a] = 0
            if a > 0:
                break
            a = -1
        if a < 0:
            return cost
        bd = -1e-09 * cost
        bm = (0, 0, 0, 0)
        i = pos[a]
        for c in nb[a]:
            j = pos[c]
            for typ in (0, 1):
                if typ == 0:
                    l, r = (min(i, j) + 1, max(i, j))
                else:
                    l, r = (min(i, j), max(i, j) - 1)
                if l < 1 or l >= r:
                    continue
                c1, T, e = append(o, X, t, W, S, t[l - 1], o[l - 1], l, r, True)
                c2, T, e = append(o, X, t, W, S, T, e, r + 1, n - 1, False)
                d = S[l] + c1 + c2 - cost
                if d < bd:
                    bd = d
                    bm = (1, l, r, 0)
            for sl in SEG:
                for side in (0, 1):
                    p, q = (i, i + sl - 1) if side == 0 else (i - sl + 1, i)
                    if p < 1 or q >= n or p <= j <= q:
                        continue
                    for after in (0, 1):
                        k = j if after else j - 1
                        if k < 0 or p - 1 <= k <= q:
                            continue
                        for rv in (False, True):
                            if k > q:
                                c1, T, e = append(o, X, t, W, S, t[p - 1], o[p - 1], q + 1, k, False)
                                c2, T, e = append(o, X, t, W, S, T, e, p, q, rv)
                                c3, T, e = append(o, X, t, W, S, T, e, k + 1, n - 1, False)
                                d = S[p] + c1 + c2 + c3 - cost
                            else:
                                c1, T, e = append(o, X, t, W, S, t[k], o[k], p, q, rv)
                                c2, T, e = append(o, X, t, W, S, T, e, k + 1, p - 1, False)
                                c3, T, e = append(o, X, t, W, S, T, e, q + 1, n - 1, False)
                                d = S[k + 1] + c1 + c2 + c3 - cost
                            if d < bd:
                                bd = d
                                bm = (2 + int(rv), p, q, k)
        if bm[0] == 0:
            continue
        m, p, q, k = bm
        if m == 1:
            reverse(o, p, q)
            lo, hi = (p, q)
            ends = (p - 1, p, q, min(q + 1, n - 1), p, q)
        else:
            if m == 3:
                reverse(o, p, q)
            if k > q:
                reverse(o, p, q)
                reverse(o, q + 1, k)
                reverse(o, p, k)
                lo, hi = (p, k)
                z = p + k - q
                ends = (p - 1, p, z - 1, z, k, min(k + 1, n - 1))
            else:
                reverse(o, k + 1, p - 1)
                reverse(o, p, q)
                reverse(o, k + 1, q)
                lo, hi = (k + 1, q)
                z = k + 1 + q - p
                ends = (k, k + 1, z, z + 1, q, min(q + 1, n - 1))
        for z in range(lo, hi + 1):
            pos[o[z]] = z
        cost = prefix(o, X, w, t, W, S)
        for z in ends:
            b = o[z]
            if act[n + 1 + b] == 0 and b > 0:
                act[n + 1 + b] = 1
                act[0] += 1
                act[act[0]] = b
        moves += 1
        if moves > stop_moves:
            return cost


@njit(cache=True)
def improve_order(o, X, w, nb, iters, seed):
    """iterated local search: local search, then `iters` small random changes, each followed by local search"""
    np.random.seed(seed)
    n = len(o)
    o = o.copy()
    pos = np.zeros(n, np.int64)
    t = np.zeros(n)
    W = np.zeros(n + 1)
    S = np.zeros(n + 1)
    for k in range(n):
        pos[o[k]] = k
    act = np.zeros(2 * n + 2, np.int64)
    for k in range(n - 1, 0, -1):
        act[0] += 1
        act[act[0]] = o[k]
        act[n + 1 + o[k]] = 1
    cost = local_search(o, X, w, nb, pos, act, t, W, S, prefix(o, X, w, t, W, S), 10 ** 9)
    c0 = cost
    bo = o.copy()
    for it in range(iters):
        sp = min(60, n - 2)
        if sp < 6:
            break
        a = 1 + int((n - sp - 1) * np.random.random() ** 1.5)
        c = np.sort(np.random.randint(0, sp, 3)) + a
        if not c[0] < c[1] < c[2]:
            continue
        p, q, r = (c[0], c[1], c[2])
        reverse(o, p, q - 1)
        reverse(o, q, r - 1)
        reverse(o, p, r - 1)
        for z in range(p, r):
            pos[o[z]] = z
        nc = prefix(o, X, w, t, W, S)
        for z in (p - 1, p, p + r - q - 1, p + r - q, r - 1, r):
            b = o[z]
            if b > 0 and act[n + 1 + b] == 0:
                act[0] += 1
                act[act[0]] = b
                act[n + 1 + b] = 1
        nc = local_search(o, X, w, nb, pos, act, t, W, S, nc, 10 ** 9)
        if nc < cost - 1e-12:
            cost = nc
            bo[:] = o
        else:
            o[:] = bo
            for z in range(n):
                pos[o[z]] = z
            prefix(o, X, w, t, W, S)
    return (bo, c0, cost)


def start(p, seed, rule=route):
    """a route with improved order, and a function that improves the order further"""
    far = AHEAD * p.budget / p.g
    o, h = visit_order(p.P, rule(p), p.index)
    near, tail = o[h <= far], p.cells[o[h > far]]
    X, w = p.cells[near], p.weight[near]
    nb = cKDTree(X).query(X, min(9, len(X)))[1][:, 1:]
    order = [np.arange(len(near))]

    def improve(seed):
        order[0] = improve_order(order[0], X, w, nb, ROUNDS, seed)[0]
        return p.metres(np.vstack([X[order[0]], tail]))

    return improve(seed), improve


def plan(p, seconds, seed, rule=route):
    """use all the time for the order of the cells"""
    t0, n = time.process_time(), 0
    Q, improve = start(p, seed, rule)
    best = p.fine.score(Q, p.budget)[0], Q
    while time.process_time() - t0 < seconds:
        n += 1
        Q = improve(1000 * n + seed)
        J = p.fine.score(Q, p.budget)[0]
        if J < best[0]:
            best = J, Q
    return best[1]
