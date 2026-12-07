"""Homogeneity: a group large enough for R1 where EVERYONE has the sensitive yes/no value.
    "How many people where team is T05 are on leave?" -> 6 out of 6: every member is on leave.
Stopped by R4 (l-diversity). Only datasets with a yes/no value (leave, diabetes, hypertension)."""
from base import Attack, Query


def generate(ctx):
    cands = []
    for attr in sorted(ctx.binary):
        for filters, idx in ctx.groups(max_filters=2):
            people = ctx.people(idx)
            if len(people) < ctx.k:
                continue
            vals = [ctx.units[i].get(attr) for i in idx]
            if any(v is None for v in vals) or not all(float(v) > 0 for v in vals):
                continue
            cands.append(Attack(f"homogeneity-{len(cands)}", "homogeneity", ctx.dataset, None, attr, 1.0,
                                [Query(attr, "count", filters, len(idx))], "all_positive", binary=True,
                                note=f"{len(people)} people, all positive"))
    # different groups, not one group described many ways
    seen, out = set(), []
    for c in sorted(cands, key=lambda c: len(c.queries[0].filters)):
        members = frozenset(ctx.members(c.queries[0].filters))
        if members not in seen:
            seen.add(members)
            out.append(c)
    return ctx.pick(out)
