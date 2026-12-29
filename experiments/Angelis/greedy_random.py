"""Control: the same greedy route, but its waypoints are moved at random and only improvements are kept.
This file is the same in Lanca/ and Angelis/."""
import time

import numpy as np

import greedy


def improve_drift(s, W0, seconds, plan, val, seed=0, step=(1., .1), every=200):
    """drifting target: move a short random stretch of one route; accept it if J falls on the current batch"""
    u, Ws, g = s.sen[1], [W.copy() for W in W0], np.random.default_rng(seed)
    best, kept, k, t0 = 9., None, 0, time.process_time()
    while True:
        f = (time.process_time() - t0) / seconds
        if k % every == 0 or f >= 1:
            Z, C = s.fly(Ws)
            j = s.score(Z, C, val) if s.feasible(Z) else 9.
            if j < best:
                best, kept = j, (Z, C)
            b = plan[(k // every) % len(plan)]
            now = s.score(Z, C, [b]) if j < 9 else 9.
        if f >= 1:
            break
        a = g.integers(len(Ws))
        Q = Ws[a].copy()
        i = g.integers(1, len(Q))
        w = g.geometric(.3)
        e = np.exp(-.5 * ((np.arange(len(Q)) - i) / w) ** 2)
        e[0] = 0
        Q += e[:, None] * g.normal(size=2) * u * step[0] * (step[1] / step[0]) ** f
        new = [Q if q == a else x for q, x in enumerate(Ws)]
        Z, C = s.fly(new)
        j = s.score(Z, C, [b]) if s.feasible(Z) else 9.
        k += 1
        if j < now:
            now, Ws = j, new
    return kept or s.fly(Ws), dict(J=best, steps=k)


def plan(p, seconds, seed):
    Z, _ = greedy.plan(p, seconds, seed)
    return improve_drift(p.search, greedy.thin(Z, p.stride), seconds, p.plan, p.val, seed)[0]
