"""Weakest baseline: fly four view widths, turn by a random angle between -90 and 90 degrees, and repeat.
This file is the same in Lanca/ and Angelis/."""
import numpy as np


def plan(p, seconds, seed):
    s, g, Ws = p.search, np.random.default_rng(seed), []
    lo, hi = np.array(s.box[:2]), np.array(s.box[2:])
    length = 8 * s.sen[1]
    for x, h in zip(s.Z0, s.H0):
        W = [x]
        for _ in range(int(s.n * s.v * s.dt / length) + 2):
            for k in range(100):  # stay in the region, and over water
                a = h + g.uniform(-.5, .5) * np.pi * (1 if k < 50 else 2)
                y = W[-1] + length * np.array([np.cos(a), np.sin(a)])
                if (y > lo).all() and (y < hi).all() and (s.sdf is None or s.sdf.at(y[None])[0] > 1.5 * s.clear):
                    break
            h = a
            W.append(y)
        Ws.append(np.array(W))
    return s.fly(Ws)
