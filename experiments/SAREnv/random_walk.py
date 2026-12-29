"""SAREnv's random walk: steps to a random neighbouring cell. Code of the authors."""
from dataloader import authors_planner


def plan(p, seconds, seed):
    return authors_planner(p, "generate_random_walk_path", seed)
