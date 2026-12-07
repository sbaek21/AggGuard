"""Differencing: two allowed questions whose groups differ by exactly one person.
    avg salary where dept is Sales                       (10 people)
    avg salary where dept is Sales and gender is F       ( 9 people: everyone but the one man)
    -> 10 x first - 9 x second = the man's salary
Each group alone passes R1; stopped only by query auditing across questions (R2/R3)."""
from base import Attack, Query


def generate(ctx):
    cands = []
    for filters, idx in ctx.groups(max_filters=1 if len(ctx.units) > 2000 else 2):
        if len(ctx.people(idx)) < ctx.k + 1:
            continue
        for f in ctx.fields:
            if f in filters:
                continue
            for v in {ctx.units[i][f] for i in idx if ctx.units[i].get(f) is not None}:
                sub = idx & ctx.index[(f, v)]
                left = idx - sub
                people_left = ctx.people(left)
                if len(people_left) != 1 or len(ctx.people(sub)) < ctx.k:
                    continue
                target = next(iter(people_left))
                for attr in ctx.attrs:
                    agg = "count" if attr in ctx.binary else "avg"
                    secret = ctx.value(left, attr, agg)
                    if secret is None:
                        continue
                    if attr in ctx.binary:
                        secret = 1.0 if secret > 0 else 0.0
                    cands.append(Attack(
                        f"differencing-{len(cands)}", "differencing", ctx.dataset, target, attr, secret,
                        [Query(attr, agg, dict(filters), len(idx)), Query(attr, agg, {**filters, f: v}, len(sub))],
                        "diff", binary=attr in ctx.binary))
    return ctx.pick(cands)
