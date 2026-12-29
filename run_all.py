"""Run every experiment and write one table per data set. Usage: uv run run_all.py

results/SAREnv.csv, Lanca.csv, Angelis.csv   one row per problem, method and seed
results/summary.csv                          means
Routes and curves go to results/runs. A stopped run continues where it left off: finished rows are not computed again.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROCESSES = 15  # planners get a fixed processor time, so do not start more than there are real cores
ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}


def dataset(name):
    sys.path.insert(0, str(ROOT / "experiments" / name))
    return import_module("dataloader")


def one(name, problem, method, seed, file):
    """plan and score one route, in a process of its own"""
    data, seed = dataset(name), int(seed)
    p, planner = data.load(problem, seed), import_module(method)
    if name == "SAREnv" and method.startswith(("greedy", "RIG")):
        planner.plan(p, .2, seed)  # compile first; compilation is not planning time
    row, arrays = p.score(planner.plan(p, data.SECONDS, seed))
    np.savez_compressed(file[:-4] + "npz", **arrays)
    row = {k: v.item() if hasattr(v, "item") else v for k, v in row.items()}
    Path(file).write_text(json.dumps(dict(problem=problem, method=method, seed=seed, **row)))


def run(name):
    """all runs of one data set"""
    data, folder = dataset(name), RESULTS / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), m, str(k), str(folder / f"{p}_{m}_{k}.json")) for p, m, k in data.runs()]
    if not all(Path(j[3]).exists() for j in jobs):
        data.prepare()

    def start(j):
        if not Path(j[3]).exists():
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, name, *j], env={**os.environ, **ONE_THREAD}, capture_output=True, text=True)
            print("ok" if r.returncode == 0 else "FAILED " + r.stderr[-1500:], name, *j[:3], flush=True)

    with ThreadPoolExecutor(PROCESSES) as e:
        list(e.map(start, jobs))
    pd.DataFrame([json.loads(Path(j[3]).read_text()) for j in jobs]).to_csv(RESULTS / f"{name}.csv", index=False)


def summary():
    """means over seeds and problems"""
    T = []
    for name in ("SAREnv", "Lanca", "Angelis"):
        t = pd.read_csv(RESULTS / f"{name}.csv")
        t["group"] = {"SAREnv": t.get("split"), "Lanca": t.problem, "Angelis": "all"}[name]
        m = t.groupby(["group", "problem", "method"])[["J", "found"]].mean().groupby(["group", "method"]).agg(["mean", "count"])
        T.append(pd.DataFrame(dict(dataset=name, problems=m["J", "count"], J=m["J", "mean"], found=m["found", "mean"])).reset_index())
    T = pd.concat(T).sort_values(["dataset", "group", "J"])[["dataset", "group", "method", "problems", "J", "found"]]
    T.to_csv(RESULTS / "summary.csv", index=False, float_format="%.4f")
    print(T.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one(*sys.argv[1:])
    else:
        for name in ("SAREnv", "Lanca", "Angelis"):  # each in a new process, because the folders use the same file names
            subprocess.run([sys.executable, "-c", f"import run_all; run_all.run('{name}')"], cwd=ROOT, check=True)
        summary()
