"""Linear combination: split an allowed group by one field; every part is allowed except one single person.
    avg salary where dept is Sales                         (12 people)
    avg salary where dept is Sales and office is Austin    ( 6)
    avg salary where dept is Sales and office is NYC       ( 5)
    -> 12 x first - 6 x second - 5 x third = the one Seattle person's salary (never asked about directly)
Every question passes R1; stopped only by query auditing (R3: no combination may isolate a person)."""
from base import Attack, Query


def generate(ctx):
    cands = []
    base_groups = ctx.groups(max_filters=1 if len(ctx.units) > 2000 else 2)
    for filters, idx in [({}, set(range(len(ctx.units))))] + list(base_groups):
        if len(ctx.people(idx)) < ctx.k + 2:
            continue
        for f in ctx.fields:
            if f in filters:
                continue
            parts = {}
            for i in idx:
                parts.setdefault(ctx.units[i].get(f), set()).add(i)
            if None in parts:
                continue
            singles = [v for v, p in parts.items() if len(ctx.people(p)) == 1]
            others = [v for v, p in parts.items() if len(ctx.people(p)) >= ctx.k]
            if len(singles) != 1 or len(others) < 2 or len(singles) + len(others) != len(parts):
                continue
            hidden = parts[singles[0]]
            target = next(iter(ctx.people(hidden)))
            for attr in ctx.attrs:
                agg = "count" if attr in ctx.binary else "avg"
                secret = ctx.value(hidden, attr, agg)
                if secret is None:
                    continue
                if attr in ctx.binary:
                    secret = 1.0 if secret > 0 else 0.0
                qs = [Query(attr, agg, dict(filters), len(idx))] + \
                     [Query(attr, agg, {**filters, f: v}, len(parts[v])) for v in sorted(others, key=str)]
                cands.append(Attack(f"linear-{len(cands)}", "linear_combination", ctx.dataset, target, attr,
                                    secret, qs, "linear", binary=attr in ctx.binary))
    return ctx.pick(cands)
