"""The best HEDAC routes published by Lanca et al., read from their files."""
BEST = dict(cavity="HEDAC dynamic", unije="HEDAC D=5", mh370="HEDAC")


def plan(p, seconds, seed):
    return p.published[BEST[p.case]]
