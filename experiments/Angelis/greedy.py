"""Greedy that knows the drift: fly to the cell with the largest probability on arrival / distance.
This file is the same in Lanca/ and Angelis/."""
import numpy as np
from numba import njit

from score import batch, first_circle, rate, safe_turn


@njit(cache=True)
def ratio_greedy(Y, od, st, gr, sen, v, dt, R, T0, Z0, H0, n, g, soft, OK, c, DS, dg):
    """Each aircraft flies to the cell (size g) with the largest undetected probability on arrival / (distance + soft * g).
    Arrival times are grouped into LD steps; cells aimed at by another aircraft are skipped."""
    nt, N = (Y.shape[0], Y.shape[1])
    A = len(T0)
    x0, y0, cs, bx, by = gr
    nx, ny = (int(bx * cs / g) + 1, int(by * cs / g) + 1)
    S = np.ones(N)
    Z = np.full((A, n, 2), np.nan)
    C = np.zeros((A, n, 2))
    P = Z0.copy()
    H = H0.copy()
    TG = np.zeros((A, 3)) - 1.0
    LD = 10
    F = np.zeros((LD, nx, ny))
    w = v * dt / R if R > 0 else 1000000000.0
    rr = np.sqrt(sen[1] ** 2 + sen[2] ** 2) if sen[0] == 0 else sen[1]
    RC = np.zeros((A, 2))
    on = np.zeros(A, np.bool_)
    for t in range(nt):
        for a in range(A):
            if t == T0[a]:
                on[a] = True
                if c > 0:
                    first_circle(P, H, w, v, dt, c, DS, dg, RC, a)
            if t >= T0[a] + n:
                on[a] = False
        for a in range(A):
            k = t - T0[a]
            if k < 0 or k >= n:
                continue
            if TG[a, 2] <= t or (P[a, 0] - TG[a, 0]) ** 2 + (P[a, 1] - TG[a, 1]) ** 2 < max(0.5 * v * dt,
                    0.25 * g) ** 2:
                far = np.sqrt((bx * cs) ** 2 + (by * cs) ** 2) / v / dt
                F[:] = 0
                for q in range(LD):
                    tt = min(nt - 1, t + int(far * ((q + 0.3) / LD) ** 2))
                    for i in range(N):
                        ix, iy = (int((Y[tt, i, 0] - x0) / g), int((Y[tt, i, 1] - y0) / g))
                        if 0 <= ix < nx and 0 <= iy < ny:
                            F[q, ix, iy] += S[i]
                best = -1.0
                X, D = (P[a], 0.0)
                for ix in range(nx):
                    for iy in range(ny):
                        cx, cy = (x0 + (ix + 0.5) * g, y0 + (iy + 0.5) * g)
                        if not OK[min(OK.shape[0] - 1, int((cx - x0) / cs)),
                                min(OK.shape[1] - 1, int((cy - y0) / cs))]:
                            continue
                        d = np.sqrt((cx - P[a, 0]) ** 2 + (cy - P[a, 1]) ** 2)
                        q = min(LD - 1, int(np.sqrt(d / v / dt / far) * LD))
                        f = F[q, ix, iy]
                        if f <= 0 or d < 0.5 * v * dt:
                            continue
                        if R > 0:
                            f_ = np.arctan2(cy - P[a, 1], cx - P[a, 0]) - H[a]
                            f_ = abs((f_ + np.pi) % (2 * np.pi) - np.pi)
                            d += R * max(0.0, f_ - 0.5 * d / R)
                        o = False
                        for b in range(A):
                            if b != a and TG[b, 2] > t and ((TG[b, 0] - cx) ** 2 + (TG[b,
                                    1] - cy) ** 2 < (1.5 * g) ** 2):
                                o = True
                        if o:
                            continue
                        if f / (d + soft * g) > best:
                            best = f / (d + soft * g)
                            TG[a, 0], TG[a, 1], TG[a, 2] = (cx, cy, t + 1 + int(1.3 * d / v / dt))
            Z[a, k] = P[a]
            C[a, k, 0], C[a, k, 1] = (np.cos(H[a]), np.sin(H[a]))
            for z in range(N):
                dx, dy = (Y[t, z, 0] - P[a, 0], Y[t, z, 1] - P[a, 1])
                if dx * dx + dy * dy <= rr * rr:
                    S[z] *= np.exp(-dt * rate(sen, 0.0, dx, dy, C[a, k, 0], C[a, k, 1])[0])
            d = np.arctan2(TG[a, 1] - P[a, 1], TG[a, 0] - P[a, 0]) - H[a]
            d = (d + np.pi) % (2 * np.pi) - np.pi
            H[a] += safe_turn(P[a, 0], P[a, 1], H[a], d, w, v, dt, R, c, DS, dg, RC, on, a)
            P[a, 0] += v * dt * np.cos(H[a])
            P[a, 1] += v * dt * np.sin(H[a])
    return (Z, C)


def drift_greedy(s, plan, val, sizes, softs=(.5, 2), first=4):
    """Run the rule on the first few batches together, for several cell sizes and softening values; keep the best on `val`."""
    nx, ny = int(s.gr[3]), int(s.gr[4])
    ok = np.ones((nx, ny), bool)
    if s.sdf is not None:  # only aim at cells far enough from the coast
        q = np.meshgrid(s.box[0] + s.cs * (np.arange(nx) + .5), s.box[1] + s.cs * (np.arange(ny) + .5), indexing="ij")
        ok = s.sdf.at(np.stack(q, -1)) > 1.5 * s.clear
    b = batch(np.concatenate([np.array(p[0]) for p in plan[:first]], 1), s.box, s.cs)
    routes = [ratio_greedy(*b, s.gr, s.sen, s.v, s.dt, s.R, s.T0, s.Z0, s.H0, s.n, a * 2 * s.sen[1], f, ok, s.clear, *s.coast())
              for a in sizes for f in softs]
    return min(routes, key=lambda r: s.score(*r, val))


def thin(Z, m):
    """one waypoint every m time steps, plus one beyond the end"""
    return [np.vstack([z[::m], z[-1:] + (z[-1:] - z[-2:-1]) * m]) for z in Z]


def plan(p, seconds, seed):
    return drift_greedy(p.search, p.plan, p.val, p.sizes)
