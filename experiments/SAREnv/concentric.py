"""SAREnv's concentric circles. Code of the authors."""
from dataloader import authors_planner


def plan(p, seconds, seed):
    return authors_planner(p, "generate_concentric_circles_path", seed)
