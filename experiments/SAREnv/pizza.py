"""SAREnv's pizza zigzag: one sector after the other. Code of the authors."""
from dataloader import authors_planner


def plan(p, seconds, seed):
    return authors_planner(p, "generate_pizza_zigzag_path", seed)
