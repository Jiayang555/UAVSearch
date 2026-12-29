"""Every data-set folder uses the same file names, so a test loads modules with folder(name)."""
import importlib
import os
import sys
from pathlib import Path

os.environ.update(NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parent.parent


def folder(name, *modules):
    here = str(ROOT / "experiments" / name)
    for k in [k for k, m in sys.modules.items() if (getattr(m, "__file__", None) or "").startswith(str(ROOT / "experiments"))]:
        del sys.modules[k]
    sys.path[:] = [here] + [p for p in sys.path if not p.startswith(str(ROOT / "experiments"))]
    return [importlib.import_module(m) for m in modules]
