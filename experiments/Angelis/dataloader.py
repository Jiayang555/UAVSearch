"""Man-overboard simulator of Angelis and Boukas (DTU). 100 people drift with wind and current; one drone, 30 minutes.

load(i, seed) returns configuration i; its score(route) flies the route in the authors' simulator, which runs unchanged.
"""
import argparse
import itertools
import random
import sys
import types
import zlib
from pathlib import Path

import numpy as np

from score import Search, batch

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "third_party/pdms-man-overboard"))
sys.modules.setdefault("yaml", types.ModuleType("yaml"))  # the simulator needs it only for configuration files

# wind speed, its spread, wind direction, its spread, current speed, its spread, spread of its direction, takeoff time,
# altitude, detection probability per second (parameter grid of their Table 5)
GRID = list(itertools.product([5., 10., 15., 20., 25.], [5., 10.], [45 * i for i in range(8)], [5., 10., 15.], [.5, 1., 1.5, 2.],
                              [.25, .5], [5., 10., 15.], [300, 600, 900, 1200], [60, 90, 120], [1., .5, .3]))
CONFIGS = random.Random(20261228).sample(GRID, 144)[24:]  # the first 24 were used for development
FLIGHT, SECONDS = 1800, 25.
METHODS = ["greedy", "greedy_random", "greedy_sgd", "random_walk", "zigzag", "boustrophedon", "spiral", "PIS", "IPIS"]


def runs():
    """every (configuration, method, seed)"""
    return [(i, m, 0) for i in range(len(CONFIGS)) for m in METHODS]


def prepare():
    pass


def play(c, planner, route=None):
    """run their simulator; returns J, people found, flight time"""
    import src.agent as agent
    from src.config import Configuration
    from src.search_patterns import SearchPattern
    from src.simulation import Simulation

    class Route(SearchPattern):
        def __init__(s, uav, x, P):
            super().__init__()
            s.type, s.points, s.num_points = "ours", route, route.shape[1]
            s.sorted_indices, s.current_index = np.arange(s.num_points), 0

        def update(s, *a):
            pass

    agent.SEARCH_PATTERNS["ours"] = Route
    ws, wv, wd, wdv, cs, cv, cdv, start, alt, p = c
    s = Simulation(config=Configuration(argparse.Namespace(
        config=None, num_people=100, sim_duration=6400, visualize=False, visualize_time=0., verbosity=0, ad=.0096, ac=.0054,
        bd=.0083, bcp=.0067, wind_mean=ws, wind_std=wv, wind_direction_mean=wd, wind_direction_std=wdv, current_mean=cs,
        current_std=cv, current_direction_mean=0, current_direction_std=cdv, uav_speed=20., uav_start_time=start,
        search_pattern=planner, uav_altitude=alt, camera_fov_x=45., camera_fov_y=45., camera_fps=30, n_std=4.,
        uav_battery_life=1800, ekf_q=4., ekf_r=1., detection_threshold=p, results_dir="results", seed=zlib.crc32(repr(c).encode()))))
    s.simulate()
    s.diagnostics()
    a = np.array(s.saved_people)
    left, k = 100 - np.cumsum(a[:, 0]), a[:, 1] - start - 1  # people still missing after second k of the flight
    f = np.full(FLIGHT, left[-1], float)
    i = (k >= 0) & (k < FLIGHT)
    f[k[i]] = left[i]
    f[:max(0, k[i].min()) if i.any() else 0] = 100
    return round(f.mean() / 100, 4), int(s.people_rescued), int(s.uav_flight_time)


def particles(c, n, rng):
    """the simulator's drift model with our own random numbers: positions during the 1800 s after takeoff"""
    ws, wv, wd, wdv, cs, cv, cdv, start, *_ = c
    e1, e2 = rng.normal(size=n) * .12, rng.normal(size=n) * .094
    side = np.arange(n) % 2 * -2. + 1  # leeway to the left or right of the wind; may flip
    X, Y, flip = np.zeros((n, 2)), np.empty((FLIGHT, n, 2), np.float32), 1 - .5 ** (1 / 3600)
    for t in range(start + FLIGHT + 1):
        w, a = ws + wv * rng.normal(size=n), np.radians(wd + wdv * rng.normal(size=n))
        u, b = cs + cv * rng.normal(size=n), np.radians(cdv * rng.normal(size=n))
        down = (.0096 + e1 / 20) * w + .0083 + e1 / 2
        cross = (side * .0054 + e2 / 20) * w + side * .0067 + e2 / 2
        sa, ca = np.sin(a), np.cos(a)
        X[:, 0] += down * sa - cross * ca + u * np.sin(b)
        X[:, 1] += down * ca + cross * sa + u * np.cos(b)
        side[rng.random(n) < flip] *= -1
        if t >= start + 1:
            Y[t - start - 1] = X
    return Y


def as_route(W):
    """Waypoints for the simulator. It divides 0 by 0 when two waypoints are exactly one step apart, hence the shift of about 1 mm."""
    Q = np.concatenate([W[1:], W[-1:] + 9 * (W[-1:] - W[-2:-1])])
    return (Q + np.random.default_rng(1).normal(size=Q.shape) * 1e-3).T


class Configuration:
    """the drift is simulated with our own random numbers; the simulator is used only in score()"""

    def __init__(s, i, seed):
        s.name, s.c, s.sizes, s.stride = i, CONFIGS[i], (1, 1.5), 2
        c, g = s.c, np.random.default_rng((zlib.crc32(repr(s.c).encode()), 7, seed))
        Ys = [particles(c, 4000, g) for _ in range(10)]
        h = np.tan(np.radians(22.5)) * c[8]  # half width of the square view
        lo = np.min([y.reshape(-1, 2).min(0) for y in Ys], 0) - 2 * h
        hi = np.max([y.reshape(-1, 2).max(0) for y in Ys], 0) + 2 * h
        cs, box = max(h, float((hi - lo).max()) / 250), (*lo, *hi)
        lam = -np.log(1 - min(c[9], .999)) * (1 + 20 * 1.27 / (2 * h))  # one chance per second, also for a target that enters in between
        s.search = Search(FLIGHT, 1., box, cs, [0, h, h, lam, 0, 0], 20., [0], [[0., 0.]], [0.], FLIGHT)
        b = [batch(y, box, cs) for y in Ys]
        s.plan, s.val = b[:-3], b[-3:-1]

    def score(s, route):
        """route: positions of our aircraft, or the name of one of the authors' planners"""
        ours = not isinstance(route, str)
        try:
            J, found, seconds = play(s.c, "ours", as_route(route[0][0])) if ours else play(s.c, route)
        except IndexError:  # their PIS planner stops in configurations 14 and 57
            return dict(J=np.nan, found=np.nan), {}
        return dict(J=J, found=found / 100, flight_seconds=seconds), dict(route=route[0].astype(np.float32)) if ours else {}


def load(i, seed=0):
    return Configuration(int(i), seed)
