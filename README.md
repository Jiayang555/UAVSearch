# UAVSearch

Code and results for the draft paper "Gradient Descent on Whole Search Routes: From Fixed to Drifting Targets".

**Not released.** No licence has been chosen and the authors have not approved publication.

## Method

Start from a greedy route, then move all its waypoints at once by gradient descent on J, the mean time a target stays undetected (lower is better). This is `greedy_sgd.py` in every folder.

## Files

There is one folder per data set and one file per method. Every method has the same function, `plan(problem, seconds, seed)`.

| Method | `experiments/SAREnv` | `experiments/Lanca` | `experiments/Angelis` |
| --- | --- | --- | --- |
| Data | 60 wilderness maps, target stands still | 3 published flow cases (cavity, Unije Channel, MH370), target drifts | man-overboard simulator, 120 configurations |
| **Ours** | `greedy_sgd` | `greedy_sgd` | `greedy_sgd` |
| Our greedy start | `greedy` | `greedy` | `greedy` |
| Control: random changes instead of the gradient | `greedy_random` | `greedy_random` | `greedy_random` |
| Random walk | `random_walk` (authors) | `random_walk` | `random_walk` |
| Published planners, authors' code | `sarenv_greedy`, `spiral`, `concentric`, `pizza` | | `zigzag`, `boustrophedon`, `spiral`, `PIS`, `IPIS` |
| Published routes, read from the authors' files | | `HEDAC_published`, `mSMC_published` | |
| Written by us from the paper | | `HEDAC` | |
| Appendix | `RIG`, `RIG_sgd` | `HEDAC_sgd` | |

`dataloader.py` reads the data and scores a route. `score.py` holds the exact score.
The algorithms are copied into each folder on purpose, so that each folder can be read alone. The copies in `Lanca` and `Angelis` must stay identical; a test checks this.

## Install

Linux, git, curl and [uv](https://docs.astral.sh/uv/). No GPU is used.

```bash
uv sync                      # environment, exact versions from uv.lock
uv run download.py all       # other people's programs, maps and ocean data (about 4 GB)
uv run pytest
```

## Run everything

```bash
uv run run_all.py
```

It writes `results/SAREnv.csv`, `Lanca.csv`, `Angelis.csv` (one row per problem, method and seed) and `summary.csv` (means). It needs about two hours on 16 cores and 131 GB of disk for simulated drift tracks (`data/sea/tracks`, can be deleted afterwards). A stopped run continues where it left off. To start again, delete `results/runs`.

Our planners stop after a fixed processor time, so scores change slightly with the machine. Compare means, not single runs. SAREnv's own greedy planner and random walk use an unseeded random generator; we seed it from outside.

The 40 held-out SAREnv maps must not be used for tuning.

## Not included

The paper derives the ideal bound; `results/ideal_bound.csv` holds its values for two flow cases, but the script is not included. The same goes for the plotting scripts. Nothing here was tested on a real drone.
