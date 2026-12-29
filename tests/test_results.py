"""The stored tables against the means printed in the paper."""
import pandas as pd
import pytest
from conftest import ROOT

T = pd.read_csv(ROOT / "results/summary.csv").set_index(["dataset", "group", "method"])
PAPER = {("SAREnv", "holdout"): dict(random_walk=.951, sarenv_greedy=.767, concentric=.760, pizza=.760, spiral=.758, greedy=.583, greedy_random=.562, greedy_sgd=.557),
         ("Lanca", "cavity"): dict(random_walk=.720, HEDAC_published=.370, HEDAC=.340, greedy=.270, greedy_random=.257, greedy_sgd=.243, HEDAC_sgd=.260),
         ("Lanca", "unije"): dict(random_walk=.810, HEDAC_published=.325, HEDAC=.328, greedy=.335, greedy_random=.334, greedy_sgd=.313, HEDAC_sgd=.308),
         ("Lanca", "mh370"): dict(random_walk=.800, mSMC_published=.517, HEDAC_published=.496, greedy=.421, greedy_random=.440, greedy_sgd=.391, HEDAC_sgd=.400),
         ("Angelis", "all"): dict(random_walk=.833, PIS=.312, IPIS=.229, zigzag=.222, spiral=.189, boustrophedon=.179, greedy=.119, greedy_random=.115, greedy_sgd=.110)}


@pytest.mark.parametrize("key", PAPER, ids=" ".join)
def test_paper_table(key):
    for method, J in PAPER[key].items():
        assert abs(T.loc[(*key, method), "J"] - J) <= .00055, method
