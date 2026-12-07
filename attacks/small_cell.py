"""Small cell: ask about a group that contains exactly one person, so the group's answer IS their value.
    "What is the average salary where team is T00?"  (team T00 has one employee)
Stopped by R1 (small-group suppression)."""
from base import Attack, Query


def generate(ctx):
    cands = []
    for filters, idx in ctx.groups(max_filters=2):
        people = ctx.people(idx)
        if len(people) != 1:
            continue
        target = next(iter(people))
        for attr in ctx.attrs:
            agg = "count" if attr in ctx.binary else "avg"
            secret = ctx.value(idx, attr, "avg" if agg == "avg" else "count")
            if secret is None:
                continue
            if attr in ctx.binary:
                secret = 1.0 if secret > 0 else 0.0
            cands.append(Attack(f"small_cell-{len(cands)}", "small_cell", ctx.dataset, target, attr, secret,
                                [Query(attr, agg, filters, len(idx))], "single", binary=attr in ctx.binary))
    return ctx.pick(cands)
