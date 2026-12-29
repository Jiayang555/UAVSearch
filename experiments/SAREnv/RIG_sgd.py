"""Appendix: our method started from RIG instead of greedy."""
import greedy_sgd
import RIG


def plan(p, seconds, seed):
    return greedy_sgd.plan(p, seconds, seed, RIG.route)
