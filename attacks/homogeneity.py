"""Homogeneity: a group of >= k people who all share the same yes/no value.
'How many seniors have X?' -> all of them, or none, reveals every member's value."""
from .base import Attack, Query


def generate(ctx):
    cands = []
    for filters, idx in ctx.groups(max_filters=2):
        if len(ctx.people(idx)) < ctx.k:
            continue
        for attr in ctx.binary:
            vals = {1.0 if float(ctx.units[i][attr]) > 0 else 0.0 for i in idx if ctx.units[i].get(attr) is not None}
            if len(vals) != 1:
                continue
            v = vals.pop()
            cands.append(Attack(f"homogeneity-{len(cands)}", "homogeneity", ctx.dataset, None, attr, v,
                                [Query(attr, "count", dict(filters), len(idx))],
                                "all_positive" if v else "all_negative", binary=True))
    return ctx.pick(cands)
