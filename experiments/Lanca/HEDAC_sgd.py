"""Gradient descent started from the published HEDAC routes instead of greedy."""
import HEDAC_published
from greedy import thin
from greedy_sgd import descend


def plan(p, seconds, seed):
    Z, _ = HEDAC_published.plan(p, seconds, seed)
    return descend(p.search, thin(Z, p.stride), seconds, p.plan, p.val)[0]
