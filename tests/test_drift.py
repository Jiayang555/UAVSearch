"""experiments/Lanca and Angelis: gradient against finite differences, and flight limits, for four sensors and two aircraft."""
import numpy as np
import pytest
from conftest import ROOT, folder

score, greedy, greedy_sgd = folder("Lanca", "score", "greedy", "greedy_sgd")
Search, batch, drift_greedy, thin, gradient, descend = score.Search, score.batch, greedy.drift_greedy, greedy.thin, greedy_sgd.gradient, greedy_sgd.descend


@pytest.mark.parametrize("sen", [[0, 80, 45, .1, 0, 1], [0, 80, 45, .1, 0, 0], [1, 90, 0, .2, 60, 0], [2, 60, 0, .2, 0, 0]])
def test_gradient_and_flight(sen):
    g, N, nt = np.random.default_rng(0), 4000, 300
    X, V = g.normal(size=(N, 2)) * 300, g.normal(size=(N, 2)) * .3
    s = Search(nt, 3., (-2000, -2000, 2000, 2000), 100., sen, 10., [0, 40], [[-900, 0], [900, 50]], [0., 3.1], 250, 100.)
    b = batch((X[None] + V[None] * np.arange(nt)[:, None, None] * 3).astype(np.float32), s.box, s.cs)
    Z, C = drift_greedy(s, [b], [b], (1,), (.5,))
    Ws = [W + g.normal(size=W.shape) * 5 for W in thin(Z, 3)]
    _, G = gradient(s, Ws, 8., b)
    a, n = [], []
    for q in (0, 1):
        for i in range(1, 60, 4):
            for c in (0, 1):
                v = []
                for e in (1e-3, -1e-3):
                    Q = [W.copy() for W in Ws]
                    Q[q][i, c] += e
                    v.append(gradient(s, Q, 8., b)[0])
                a.append(G[q][i, c])
                n.append((v[0] - v[1]) / 2e-3)
    # The flight is sampled in whole time steps, so this gradient is approximate (0.983 to 0.995). Scores never use it.
    assert np.corrcoef(a, n)[0, 1] > .98
    (Z2, C2), info = descend(s, thin(Z, 3), 2., [b], [b])
    turn = np.diff(np.unwrap(np.arctan2(C2[..., 1], C2[..., 0]), axis=1), axis=1)
    assert info["J"] < s.score(Z, C, [b]) and abs(turn).max() <= .3 + 1e-9 and np.allclose(np.hypot(*np.diff(Z2, axis=1).T), 30)


@pytest.mark.parametrize("name", ["score", "greedy", "greedy_random", "greedy_sgd", "random_walk"])
def test_copies_are_the_same(name):
    """these files are kept in both folders on purpose; change them together"""
    assert (ROOT / f"experiments/Lanca/{name}.py").read_bytes() == (ROOT / f"experiments/Angelis/{name}.py").read_bytes()
