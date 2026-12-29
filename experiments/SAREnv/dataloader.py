"""SAREnv: 60 wilderness maps of where a lost person may be. The person does not move. One drone, 100 km.

load(i, seed) returns one map; its score(route) gives J and the share of the probability seen.
"""
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

from score import Scorer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
sys.path.append(str(ROOT / "third_party/SAREnv"))
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

RADIUS = float(80 * np.tan(np.radians(45 / 2)))  # SAREnv default camera: 80 m altitude, 45 degree view
BUDGET, SECONDS, SEEDS = 1e5, 30., 5
SPLIT = {k: sum(v.values(), []) for k, v in json.loads((DATA / "split.json").read_text()).items() if k in ("dev", "holdout")}
METHODS = ["greedy", "greedy_random", "greedy_sgd", "random_walk", "sarenv_greedy", "spiral", "concentric", "pizza", "RIG", "RIG_sgd"]
ONE_SEED = ("spiral", "concentric", "pizza")  # nothing random in them


def runs():
    """every (map, method, seed)"""
    return [(i, m, k) for k in range(SEEDS) for i in SPLIT["dev"] + SPLIT["holdout"] for m in METHODS if k == 0 or m not in ONE_SEED]


def read(i):
    """probability map, bounds, centre and radius of map i, as SAREnv builds them"""
    f = DATA / f"cache/{i}.npz"
    if not f.exists():
        import geopandas as gpd
        import sarenv
        from shapely.geometry import Point
        L = sarenv.DatasetLoader(str(DATA / f"scenes/{i}"))
        it = L.load_environment("medium")
        c = gpd.GeoSeries([Point(it.center_point)], crs=4326).to_crs(L._projected_crs).iloc[0]
        f.parent.mkdir(exist_ok=True)
        np.savez(f, heat=it.heatmap, bounds=it.bounds, center=[c.x, c.y], R=it.radius_km * 1000, mpb=L._meter_per_bin)
    return dict(np.load(f))


def prepare():
    for i in SPLIT["dev"] + SPLIT["holdout"]:
        read(i)


class Map:
    """one map with three scorers (6, 3 and 1.3 m points) and the cells used for the visiting order"""

    def __init__(s, i):
        d = read(i)
        s.name, s.heat, s.bounds, s.center, s.radius = i, d["heat"], tuple(d["bounds"]), d["center"], float(d["R"])
        s.budget = BUDGET
        s.coarse, s.fine, s.exact = (Scorer(s.heat, s.bounds, RADIUS, m) for m in (5, 10, 23))
        s.g = g = 2 * RADIUS
        s.origin = np.array([s.bounds[0] + RADIUS, s.bounds[1] + RADIUS])
        S = s.coarse
        ix = ((np.arange(S.p.shape[1]) + .5) * S.h // g).astype(int)
        iy = ((np.arange(S.p.shape[0]) + .5) * S.ph // g).astype(int)
        P = np.zeros((ix.max() + 1, iy.max() + 1))
        np.add.at(P, (ix[None, :].repeat(len(iy), 0), iy[:, None].repeat(len(ix), 1)), S.p)
        jx, jy = np.nonzero(P > 0)
        p = P[jx, jy]
        s.P = np.zeros((jx.max() + 2, jy.max() + 2))
        s.P[jx, jy] = p
        s.x, s.y = (np.array(s.center) - s.origin) / g
        s.cells = np.vstack([[s.x, s.y], np.c_[jx, jy]]).astype(float)  # cell 0 is the start
        s.weight = np.r_[0, p]
        s.index = np.full(s.P.shape, 0)
        s.index[jx, jy] = np.arange(1, len(p) + 1)

    def metres(s, Q):
        """from cell numbers to metres"""
        Q = Q * s.g + s.origin
        Q[0] = s.center
        return Q

    def score(s, route):
        """numbers for the table, and the share found after every 250 m"""
        J, found = s.exact.score(route, BUDGET)
        T = s.fine.hits(route, BUDGET)
        share = np.histogram(T, np.arange(0, BUDGET + 1, 250), weights=s.fine.p)[0].cumsum()
        split = "dev" if s.name in SPLIT["dev"] else "holdout"
        return dict(split=split, J=J, found=found), dict(route=np.asarray(route, np.float64), share=share.astype(np.float32))


def load(i, seed=0):
    return Map(int(i))


def authors_planner(s, name, seed):
    """run a planner that comes with SAREnv, unchanged"""
    from sarenv.analytics import paths
    rng = np.random.default_rng
    np.random.default_rng = lambda x=None: rng(seed if x is None else x)  # SAREnv uses an unseeded generator
    Q = getattr(paths, name)(center_x=s.center[0], center_y=s.center[1], max_radius=s.radius, fov_deg=45., altitude=80., overlap=0, num_drones=1,
                             path_point_spacing_m=10., transition_distance_m=50., border_gap_m=15., probability_map=s.heat, bounds=s.bounds,
                             budget=max(BUDGET, .6 * np.pi * s.radius**2 / (2 * RADIUS)))[0]
    np.random.default_rng = rng
    Q = np.array(Q.coords)
    if np.hypot(*(Q[0] - s.center)) > 0:
        Q = np.vstack([s.center, Q])  # the flight from the centre to the first point counts
    return Q
