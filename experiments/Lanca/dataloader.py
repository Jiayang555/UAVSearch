"""Three published flow cases of Lanca et al. (osf.io/3a6xc): cavity, unije, mh370. Targets drift with the water.

load(name, seed) returns one problem; its score(route) gives J and the share of targets found.
name + "_current0.8"  plan with a current that is 20% too slow, score in the true one
name + "_batches1"    plan with one fixed batch of tracks instead of a new batch at every step
The sensor rates of unije and mh370 were checked against the detections recorded by the authors.
"""
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from score import Coast, Search, batch

ROOT = Path(__file__).resolve().parents[2]
SEA = ROOT / "data/sea"
OSF1, OSF2, OSF3 = (SEA / "osf" / n for n in ("Case_01_Cavity_flow_exploration", "Case_02_Unije_channel_exploration", "Case_03_MH370_search"))
SECONDS, SEEDS = 300., 5
BATCHES = dict(cavity=(5000, 26), unije=(10000, 46), mh370=(10000, 26))  # tracks per batch, number of batches
ERROR_BATCHES = 16
STRIDE = dict(cavity=6, unije=6, mh370=5)  # time steps between waypoints
METHODS = ["greedy", "greedy_random", "greedy_sgd", "random_walk", "HEDAC", "HEDAC_published", "HEDAC_sgd"]


def runs():
    """every (problem, method, seed)"""
    r = [(c, m, k) for k in range(SEEDS) for c in BATCHES for m in METHODS
         if (k == 0 or m != "HEDAC_published") and (c, m) != ("mh370", "HEDAC")]
    r += [("mh370", "mSMC_published", 0)]
    r += [(f"{c}_current{x}", m, k) for k in range(3) for c in ("cavity", "unije") for x in (.8, 1.2) for m in ("greedy", "greedy_sgd", "HEDAC")]
    return r + [(f"unije_batches{b}", "greedy_sgd", k) for k in range(3) for b in (1, 4)]


def hazard(p):
    """detection rate that finds a target with probability p in one unit of time"""
    return -np.log(1 - p)


# ---------- flow and drift ----------

class Flow:
    """velocity on a regular grid, linear in time"""

    def __init__(s, U, ts, x0, y0, h):
        s.U, s.ts, s.x0, s.y0, s.h = U, np.asarray(ts, float), x0, y0, np.broadcast_to(h, 2)

    def __call__(s, X, t):
        c = [(X[:, 0] - s.x0) / s.h[0], (X[:, 1] - s.y0) / s.h[1]]
        f = lambda k: np.stack([map_coordinates(s.U[k][..., a], c, order=1, mode="nearest") for a in (0, 1)], 1)
        if len(s.ts) == 1:
            return f(0)
        k = min(len(s.ts) - 2, max(0, np.searchsorted(s.ts, t, "right") - 1))
        w = min(1., max(0., (t - s.ts[k]) / (s.ts[k + 1] - s.ts[k])))
        return (1 - w) * f(k) + w * f(k + 1)


def raster(C, vals, h, pad=0):
    """cell values of the flow solver on a regular grid (weighted mean of the 4 nearest cells)"""
    x0, y0 = C[:, :2].min(0) - pad
    nx, ny = np.ceil((C[:, :2].max(0) + pad - (x0, y0)) / h).astype(int) + 1
    g = np.stack(np.meshgrid(x0 + h * np.arange(nx), y0 + h * np.arange(ny), indexing='ij'), -1)
    d, i = cKDTree(C[:, :2]).query(g.reshape(-1, 2), 4)
    w = 1 / (d + 1e-09 * h) ** 2
    w /= w.sum(1, keepdims=True)
    return ([np.einsum('ij,ij...->i...', w, v[i]).reshape(nx, ny, *v.shape[1:]) for v in vals],
            d[:, 0].reshape(nx, ny), x0, y0)


def seed_targets(C, A, T, n, rng):
    """starting points drawn from the initial probability T on cells with centres C and areas A"""
    w = np.maximum(T, 0) * A
    k = rng.choice(len(w), n, p=w / w.sum())
    return C[k, :2] + rng.uniform(-.5, .5, (n, 2)) * np.sqrt(A[k])[:, None]


def advect(F, X, times, D, rng, hmax, coast=None):
    """drift with the flow F (midpoint rule) and random spreading D; targets do not cross the coast"""
    out = np.empty((len(times), len(X), 2), np.float32)
    out[0] = X
    X = X.copy()
    for k in range(1, len(times)):
        m = max(1, int(np.ceil((times[k] - times[k - 1]) / hmax)))
        h = (times[k] - times[k - 1]) / m
        for q in range(m):
            t = times[k - 1] + q * h
            new = X + h * F(X + h / 2 * F(X, t), t + h / 2)
            if D:
                new = new + rng.normal(size=X.shape) * np.sqrt(2 * D * h)
            if coast is not None:
                ashore = coast.at(new) < 0
                new[ashore] = X[ashore]
            X = new
        out[k] = X
    return out


# ---------- the three cases. Each returns the Search, a function that simulates tracks, the flow,
# the published routes and the authors' 1,000 target tracks ----------

def routes(parts):
    """published positions and headings of all aircraft"""
    Z, H = (np.concatenate([p[k] for p in parts]) for k in ("AXY", "AD"))
    return Z, np.stack([np.cos(H), np.sin(H)], -1), H


def cavity():
    f, h = np.load(SEA / "cavity_flow.npz"), .005
    (U,), d, x0, y0 = raster(f["C"], [f["U"][:, :2]], h)
    F = Flow([U], [0], x0, y0, h)
    x, y = np.meshgrid(*[(np.arange(200) + .5) * h] * 2, indexing="ij")
    coast = Coast(~((x > .7) & (x < .8) & (y > .2) & (y < .6)), 0, 0, h)

    def tracks(n, seed):
        X = seed_targets(f["C"], f["A"], f["T0"][:, 0], n, np.random.default_rng(seed))
        return advect(F, X, np.arange(4501) * .2, 0, None, .2, coast)

    H = {"HEDAC " + w: routes([np.load(OSF1 / f"Case_01_{w}_probability_field/case_01_{w}_probability_search_final_state.npz")])
         for w in ("dynamic", "static")}
    tg = np.load(OSF1 / "case_01_advected_targets_positions.npz")["advected_targets"].transpose(1, 0, 2)[:, :, :2].astype(np.float32)
    Z, _, A = H["HEDAC dynamic"]
    s = Search(4501, .2, (0, 0, 1, 1), .02, [1, .015, 0, hazard(.8) / 2 * .8, .015, 0], .015, [0] * 3, Z[:, 0], A[:, 0], 4501, .01, coast, .01)
    return s, tracks, F, H, tg


def unije():
    f, h = np.load(SEA / "unije_flow.npz"), 25.
    vs, d, x0, y0 = raster(f["C"], list(f["U"]), h, 100.)
    inside = d < 1.0 * np.sqrt(f["A"].max()) * .75
    coast, F = Coast(inside, x0 - h / 2, y0 - h / 2, h), Flow(vs, f["ts"], x0, y0, h)

    def tracks(n, seed, D=5.):
        g = np.random.default_rng(seed)
        X = seed_targets(f["C"], f["A"], f["T0"][:, 0], n, g)
        X = advect(F, X, np.arange(0, 10801, 30.), D, g, 30., coast)[-1].astype(float)  # 3 h before the search begins
        return advect(F, X, np.arange(3600, 7101) * 3., D, g, 3., coast)

    H = {}
    for w, folder, D in (("uncertainty_compensated", "Case_02_uncertainty_compensated", 5), ("not_uncertainty_compensated", "Case_02_without_uncertainty_compensation", 0)):
        z = zipfile.ZipFile(OSF2 / folder / f"Case_02_{w}_search_mission.zip")
        p = [np.load(io.BytesIO(z.read(f"Case_02_{w}_search_mission/phase_{k}_search_final_state.npz"))) for k in range(1, 7)]
        H[f"HEDAC D={D}"] = routes(p)
        T0 = [int(round(float(q["time"]) / 3)) - 500 - 3600 for q in p for _ in range(5)]
    Z, _, A = H["HEDAC D=0"]
    tg = np.load(OSF2 / "case_02_advected_targets_positions.npz")["advected_targets"].transpose(1, 0, 2)[3600:, :, :2].astype(np.float32)
    box = (x0, y0, x0 + h * inside.shape[0], y0 + h * inside.shape[1])
    s = Search(3501, 3., box, 100., [0, 80, 45, hazard(.75) / 9, 0, 1], 10., T0, Z[:, 0], A[:, 0], 501, 100., coast, 50.)
    return s, tracks, F, H, tg


def mh370():
    """Five 3-hour missions about a day apart, while the targets drift for about 24 days. The sensor is fitted to the
    published detection records, see sensors()."""
    f, z = np.load(SEA / "mh_init.npz"), np.load(OSF3 / "x/OpenFOAM_case_generator/velocity.npz")
    F = Flow(np.stack([z["vx"], z["vy"]], -1), (z["time"] - z["time"][0]) * 3600, z["x"][0], z["y"][0], (z["x"][1] - z["x"][0], z["y"][1] - z["y"][0]))
    y = np.load(OSF3 / "advected_targets_positions.npz")
    T, H, n = y["timesteps"], {}, 1081
    for w in ("HEDAC", "mSMC"):
        p = [np.load(OSF3 / f"x/{w}_results/search_mission_{m}.npz") for m in range(1, 6)]
        H[w] = routes(p)
        if w == "HEDAC":
            T0 = [n * m for m, q in enumerate(p) for _ in range(len(q["AXY"]))]
            last = [int(np.argmin(abs(T - float(q["time"])))) for q in p]
    ix = np.concatenate([np.arange(k - n + 1, k + 1) for k in last])
    ts, tg = T[ix], y["advected_targets"].transpose(1, 0, 2)[ix, :, :2].astype(np.float32)

    def tracks(N, seed, D=5.):
        g, out = np.random.default_rng(seed), []
        X = seed_targets(f["C"], f["A"], f["T"], N, g)
        X = advect(F, X, np.append(np.arange(0, ts[0], 1800.), ts[0]), D, g, 1800)[-1].astype(float)
        for m in range(5):
            if m:
                X = advect(F, X, np.linspace(ts[n * m - 1], ts[n * m], 47), D, g, 1800)[-1].astype(float)
            q = advect(F, X, ts[n * m:n * (m + 1)][::20], D, g, 200.)  # every 20th step, linear in between
            X = q[-1].astype(float)
            k = np.arange(n) / 20
            i = np.minimum(k.astype(int), 53)
            a = (k - i)[:, None, None].astype(np.float32)
            out.append(q[i] * (1 - a) + q[i + 1] * a)
        return np.concatenate(out)

    Z, b = H["HEDAC"][0], 450e3
    s = Search(5 * n, 10., (-b, -b, b, b), 3000., [1, 2525., 0, .0675, 872., 0], 105., T0, Z[:, 0], np.zeros(len(Z)), n)
    return s, tracks, F, H, tg


CASES = dict(cavity=cavity, unije=unije, mh370=mh370)


# ---------- drift tracks on disk, shared by all processes ----------

def store(case, k, speed=1.):
    """batch k of a case; speed != 1 multiplies the current"""
    n, first, name = BATCHES[case][0], 10000, case
    if speed != 1:
        first, name = 30000, f"{case}_current{speed:g}"
    folder = SEA / "tracks" / name
    if (folder / f"st{k}.npy").exists():
        return
    s, tracks, F, *_ = CASES[case]()
    if speed != 1:
        F.U = [u * speed for u in F.U]
    folder.mkdir(parents=True, exist_ok=True)
    for a, b in zip(("Y", "od", "st"), batch(tracks(n, first + k), s.box, s.cs)):
        np.save(folder / f"{a}{k}.npy", b)


def prepare():
    """simulate the drift tracks: 130 GB in data/sea/tracks, a few minutes; can be deleted after the runs"""
    for c in CASES:
        with ProcessPoolExecutor(6 if c == "mh370" else 10) as e:
            list(e.map(partial(store, c), range(BATCHES[c][1])))
            for x in (.8, 1.2) if c != "mh370" else ():
                list(e.map(partial(store, c, speed=x), range(ERROR_BATCHES)))


def stored(name, k):
    return tuple(np.load(SEA / f"tracks/{name}/{a}{k}.npy", mmap_mode="r") for a in ("Y", "od", "st"))


class Case:
    """plan: batches for planning, val: batches that decide which route is kept. The test batches are read only in score()."""

    def __init__(s, name, seed):
        s.name, (s.case, _, variant) = name, name.partition("_")
        s.search, _, s.flow, H, s.targets = CASES[s.case]()
        s.published = {k: v[:2] for k, v in H.items()}
        s.sizes, s.stride = (.5, 1) if s.case == "mh370" else (1, 2), STRIDE[s.case]
        n = BATCHES[s.case][1]
        s.test = [stored(s.case, k) for k in range(n - 4, n)]
        source, count = (name, ERROR_BATCHES) if variant.startswith("current") else (s.case, n - 4)
        b = [stored(source, int(k)) for k in np.random.default_rng(seed).permutation(count)]
        s.val, s.plan = b[:2], b[2:]
        if variant.startswith("batches"):
            s.plan = s.val = s.plan[:int(variant[7:])]

    def score(s, route):
        """J on fresh tracks, on the tracks used to select the route, and on the authors' 1,000 tracks"""
        Z, C = route
        a = [s.search.curve(Z, C, b) for b in s.test]
        J, c = s.search.curve(Z, C, batch(s.targets, s.search.box, s.search.cs))
        share = np.mean([x[1] for x in a], 0)
        return (dict(J=np.mean([x[0] for x in a]), found=1 - share[-1], J_planned=s.search.score(Z, C, s.val), J_authors_tracks=J,
                     found_authors_tracks=1 - c[-1], limits_kept=s.search.feasible(Z)),
                dict(route=np.asarray(Z, np.float32), share=(1 - share).astype(np.float32)))


def load(name, seed=0):
    return Case(name, seed)
