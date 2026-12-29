"""SAREnv's spiral from the centre outwards. Code of the authors."""
from dataloader import authors_planner


def plan(p, seconds, seed):
    return authors_planner(p, "generate_spiral_path", seed)
