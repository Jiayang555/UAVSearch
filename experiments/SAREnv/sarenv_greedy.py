"""SAREnv's greedy planner: steps to the best of the 8 neighbouring cells. Code of the authors."""
from dataloader import authors_planner


def plan(p, seconds, seed):
    return authors_planner(p, "generate_greedy_path", seed)
