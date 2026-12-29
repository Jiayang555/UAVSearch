"""The mSMC routes for MH370 published by Lanca et al., read from their files."""


def plan(p, seconds, seed):
    return p.published["mSMC"]
