"""Download other people's programs and data. Usage: uv run download.py [dev|all]

dev: SAREnv, the man-overboard simulator and the 20 development maps (default)
all: also the 40 held-out maps and the ocean data (about 4 GB more)
Files that are already there are checked and kept.
"""
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEA = ROOT / "data/sea"
REPOS = {"SAREnv": ("https://github.com/namurproject/SAREnv", "0f2d344d17c0b9c18cec2176dd9b171beba727d6"),
         "pdms-man-overboard": ("https://github.com/DTU-IPL/pdms-man-overboard.git", "309ac8b5c91d926093515bde5718c91fc05d7c9e")}
ENV = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}


def git(folder, *a):
    return subprocess.run(["git", "-C", str(ROOT / "third_party" / folder), *a], env=ENV, check=True, capture_output=True, text=True).stdout.strip()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(url, f):
    subprocess.run(["curl", "-sfL", "--retry", "5", "-o", str(f), url], check=True)


def repo(name, url, rev):
    if not (ROOT / "third_party" / name / ".git").exists():
        subprocess.run(["git", "clone", "-q", url, str(ROOT / "third_party" / name)], env=ENV, check=True)
    if git(name, "rev-parse", "HEAD") != rev:
        git(name, "checkout", "-q", rev)
    print("ok", name, rev[:7], flush=True)


# ---------- wilderness maps ----------

def scene(i):
    """features.geojson is a Git LFS object; the repository stores its sha256"""
    src, out = f"sarenv_dataset/{i}", ROOT / "data/scenes" / str(i)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "features.geojson"
    want = next(l for l in git("SAREnv", "show", f"HEAD:{src}/features.geojson").splitlines() if l.startswith("oid")).split("sha256:")[1]
    if not (f.exists() and sha(f) == want):
        fetch(f"https://media.githubusercontent.com/media/namurproject/SAREnv/{REPOS['SAREnv'][1]}/{src}/features.geojson", f)
    assert sha(f) == want, f"map {i}: wrong sha256"
    shutil.copy(ROOT / "third_party/SAREnv" / src / "heatmap.npy", out)


def maps(split):
    ids = sum(json.loads((ROOT / "data/split.json").read_text())[split].values(), [])
    with ThreadPoolExecutor(8) as e:
        list(e.map(scene, ids))
    print("ok", len(ids), split, "maps", flush=True)


# ---------- ocean data (osf.io/3a6xc) ----------

def osf(entry):
    """one file; the flow archives are huge and are read in part by flow_fields()"""
    size, name, url, want = entry
    if any(k in name for k in ("openfoam_scalar_transport", "animation.mp4")):
        return
    f = SEA / "osf" / name
    f.parent.mkdir(parents=True, exist_ok=True)
    if not (f.exists() and f.stat().st_size == size):
        fetch(url, f)
    assert sha(f) == want, f"{name}: wrong sha256"
    print("ok", name, flush=True)


class Remote(io.RawIOBase):
    """a file on the web that is read piece by piece, so that single members of a large zip can be taken out"""

    def __init__(s, url, n):
        s.n, s.p, s.url = n, 0, [url, url]
        s.url[0] = s.get(0, 0)[0]

    def get(s, a, b):
        for k in range(6):  # osf.io sometimes answers with an error
            try:
                r = urllib.request.urlopen(urllib.request.Request(s.url[k % 2], headers={"Range": f"bytes={a}-{b}"}), timeout=120)
                assert r.status == 206, r.status
                return r.geturl(), r.read()
            except Exception:
                if k == 5:
                    raise
                time.sleep(5 * 2**k)

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.p

    def seek(s, o, w=0):
        s.p = o if w == 0 else (s.p if w == 1 else s.n) + o
        return s.p

    def readinto(s, b):
        k = min(len(b), s.n - s.p)
        if k <= 0:
            return 0
        d = s.get(s.p, s.p + k - 1)[1]
        b[:len(d)] = d
        s.p += len(d)
        return len(d)


def values(b):
    """list of numbers or vectors in an OpenFOAM file; None if the field is uniform"""
    s = b.decode()
    i = s.find('internalField')
    s = s[i:] if i >= 0 else s
    m = re.search('\\n(\\d+)\\s*\\n\\(', s)
    if m is None:
        return None
    n = int(m.group(1))
    body = s[m.end():]
    e = body.find('\n)')
    return np.fromstring(body[:e].replace('(', ' ').replace(')', ' '), sep=' ').reshape(n, -1)


def faces(b):
    """corner numbers of every mesh face"""
    s = b.decode()
    m = re.search('\\n(\\d+)\\s*\\n\\(', s)
    return [np.array(x.split(), int) for x in re.findall('\\d+\\(([\\d ]+)\\)', s[m.end():])]


def labels(b):
    """list of integers in an OpenFOAM file"""
    s = b.decode()
    m = re.search('\\n(\\d+)\\s*\\n\\(', s)
    return np.fromstring(s[m.end():s.rfind(')')], sep=' ', dtype=int)


def cells(rd):
    """centres and areas of the mesh cells"""
    P = values(rd('points'))
    F = faces(rd('faces'))
    ow, ne = (labels(rd('owner')), labels(rd('neighbour')))
    fc = np.array([P[f].mean(0) for f in F])
    n = ow.max() + 1
    C = np.zeros((n, 3))
    k = np.zeros(n)
    for c, f in ((ow, fc), (ne, fc[:len(ne)])):
        np.add.at(C, c, f)
        np.add.at(k, c, 1)
    A = np.zeros(n)
    for f, c in zip(F, ow):
        q = P[f]
        if np.ptp(q[:, 2]) < 1e-09 * (1 + abs(q).max()):
            A[c] += abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))) / 2
    return (C / k[:, None], A / 2, P, F, ow, ne)


def flow_fields(entries):
    """velocity, initial probability and mesh of the three cases as small npz files"""
    def remote(key):
        o = next(x for x in entries if key in x[1])
        return zipfile.ZipFile(io.BufferedReader(Remote(o[2], o[0]), 1 << 20))

    def reader(z):
        return lambda end: z.read(next(i for i in z.namelist() if i.endswith(end)))

    if not (SEA / "cavity_flow.npz").exists():
        z = remote("case_01_dynamic_probability_search_openfoam")
        g = reader(z)
        C, A, *_ = cells(lambda x: g("polyMesh/" + x))
        t0, name = min((float(i.split("/")[1]), i) for i in z.namelist() if i.endswith("/T"))
        T = values(z.read(name))
        np.savez_compressed(SEA / "cavity_flow.npz", C=C, A=A, U=values(g("100.000/U")), T0=T if T is not None else 0, t0=t0)
    if not (SEA / "unije_flow.npz").exists():
        key = "case_02_uncertaity_compensated_openfoam_scalar_transport_part_"
        g = reader(remote(key + "1"))
        C, A, *_ = cells(lambda x: g("polyMesh/" + x))

        def velocity(t):
            z = remote(key + ("1" if t <= 10800 else "2"))
            c = [i for i in z.namelist() if i.endswith(f"/{t:.3f}/U" if t else "/0/U")]
            return values(z.read(c[0]))[:, :2].astype(np.float32) if c else None

        ts = list(range(0, 21301, 600))
        with ThreadPoolExecutor(4) as e:
            U = list(e.map(velocity, ts))
        ok = [i for i, u in enumerate(U) if u is not None]
        np.savez_compressed(SEA / "unije_flow.npz", C=C, A=A, T0=values(g("part_1/0/T")), U=np.stack([U[i] for i in ok]), ts=np.array(ts)[ok])
    if not (SEA / "mh_init.npz").exists():
        d = SEA / "osf/Case_03_MH370_search/x/OpenFOAM_case_generator/OpenFOAM_case_template"
        C, A, *_ = cells(lambda x: (d / "constant/polyMesh" / x).read_bytes())
        np.savez_compressed(SEA / "mh_init.npz", C=C, A=A, T=values((d / "0/T").read_bytes())[:, 0])


def ocean():
    entries = json.loads((ROOT / "data/osf_files.json").read_text())
    with ThreadPoolExecutor(3) as e:
        list(e.map(osf, entries))
    d = SEA / "osf/Case_03_MH370_search"
    for z in d.glob("*.zip"):
        zipfile.ZipFile(z).extractall(d / "x")
    flow_fields(entries)
    print("ok ocean data", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if what not in ("dev", "all"):
        sys.exit(__doc__)
    for n, (u, r) in REPOS.items():
        repo(n, u, r)
    maps("dev")
    if what == "all":
        maps("holdout")
        ocean()
