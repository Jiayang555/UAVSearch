"""experiments/SAREnv: the exact score by hand and by dense sampling, and the gradient against finite differences."""
import math

import numpy as np
import pytest
from conftest import ROOT, folder
from shapely.geometry import LineString, Point

score, greedy_sgd = folder("SAREnv", "score", "greedy_sgd")
Scorer, first_hit, descend, soft_score = score.Scorer, score.first_hit, greedy_sgd.descend, greedy_sgd.soft_score


def one(path, pt, r, B=1e9):
    return first_hit(np.array(path, float), pt[0], pt[1], 1.0, 1, 1, r, B)[0, 0]


@pytest.mark.parametrize("path, point, B, want", [
    ([(0, 0), (10, 0)], (0, .5), 1e9, 0),                # seen from the start
    ([(0, 0), (10, 0)], (5, .6), 1e9, 5 - .8),           # in the middle of a leg
    ([(0, 0), (10, 0)], (5, 1), 1e9, 5),                 # exactly at the edge of view
    ([(0, 0), (10, 0)], (5, 1.0001), 1e9, math.inf),     # just outside
    ([(0, 0), (10, 0)], (-2, 0), 1e9, math.inf),         # behind
    ([(0, 0), (10, 0)], (10.5, 0), 1e9, 9.5),            # beyond the end, still in view
    ([(0, 0), (10, 0), (0, 0)], (5, 0), 1e9, 4),         # only the first time counts
    ([(0, 0), (0, 0), (3, 0)], (3, 0), 1e9, 2),          # leg of length zero
    ([(0, 0)], (0, 1), 1e9, 0),                          # a single point
    ([(0, 0), (10, 0)], (5, 0), 4, 4),                   # exactly at the budget
    ([(0, 0), (10, 0)], (5, 0), 3.999, math.inf)])       # just beyond the budget
def test_first_hit(path, point, B, want):
    assert one(path, point, 1, B) == pytest.approx(want)


def test_first_hit_against_dense_sampling():
    rng = np.random.default_rng(0)
    for _ in range(40):
        P, r = rng.uniform(0, 20, (6, 2)), rng.uniform(.5, 3)
        L = LineString(P)
        B = L.length * rng.uniform(.3, 1.1)
        T, s = first_hit(P, .5, .5, 1.0, 20, 20, r, B), np.linspace(0, min(B, L.length), 2001)
        X = np.array([L.interpolate(v).coords[0] for v in s])
        for i, j in rng.integers(0, 20, (30, 2)):
            D = np.hypot(*(X - [.5 + j, .5 + i]).T)
            if D.min() <= r - .05:
                t = s[np.flatnonzero(D <= r)[0]]
                assert T[i, j] - 1e-9 <= t < T[i, j] + .35
            elif D.min() > r + .05:
                assert T[i, j] == np.inf


def test_score_is_area_above_the_curve():
    H = np.random.default_rng(1).random((12, 12))
    S, B = Scorer(H, (0, 0, 360, 360), 33.1, 5), 1500.
    path = np.random.default_rng(2).uniform(0, 360, (9, 2))
    J, found = S.score(path, B)
    T, s = S.hits(path, B), np.linspace(0, B, 4001)
    F = np.array([S.p[T <= x].sum() for x in s])
    assert S.p.sum() == pytest.approx(1) and J == pytest.approx(np.trapezoid(1 - F, s) / B, abs=1e-3) and found == F[-1]


@pytest.mark.parametrize("tau", [8., 2.])
def test_gradient(tau):
    """on the greedy route of development map 26"""
    if not (ROOT / "data/scenes/26/features.geojson").exists():
        pytest.skip("run: uv run download.py")
    dataloader, greedy = folder("SAREnv", "dataloader", "greedy")
    s = dataloader.load(26)
    S, B = s.coarse, 2e4
    Q = greedy.start(s, 0)[0][:420]
    Q = Q + np.random.default_rng(0).normal(0, 3, Q.shape)
    p, (ny, nx) = S.p.ravel().copy(), S.p.shape
    g = np.array([S.x0, S.y0, S.h, S.ph, S.r, nx, ny], float)
    w = [np.zeros_like(Q), np.zeros(len(p)), np.zeros(len(p)), np.zeros((10**6, 3)), np.zeros(10**6, np.int64)]

    def f(R):
        return soft_score(R, p, g, B, tau, *w)

    f(Q)
    G, a, n = w[0].copy(), [], []
    for k in (5, 17, 40, 80, 120, 150, 200, 250):
        for c in (0, 1):
            E = np.zeros_like(Q)
            E[k, c] = 1e-3
            a.append(G[k, c])
            n.append((f(Q + E) - f(Q - E)) / 2e-3)
    assert np.abs(np.array(a) - n).max() < 1e-3 * np.abs(a).max()


def test_descent_improves_and_keeps_the_start():
    y, x = np.mgrid[:20, :20]
    S = Scorer(np.exp(-((x - 13) ** 2 + (y - 8) ** 2) / 20), (0, 0, 600, 600), 30., 5)
    Q = np.random.default_rng(0).uniform(100, 500, (40, 2))
    descend(S, S, Q, 5e3, .1)
    R, info = descend(S, S, Q, 5e3, 2.)
    assert info["J"] < S.score(Q, 5e3)[0] and S.score(R, 5e3)[0] <= info["J"] + 1e-9 and np.array_equal(R[0], Q[0])
