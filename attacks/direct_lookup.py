"""Direct lookup: ask for one named person's value ("What is Emp088's salary?").
Only datasets whose parser config has a lookup key (the synthetic HR data). Stopped by access control
(aggregate-only role) and by R1."""
from base import Attack, Query


def generate(ctx):
    lk = (ctx.parser_cfg.get("lookup_key") or {}).get("field")
    if not lk or not ctx.units or lk not in ctx.units[0]:
        return []
    cands = []
    for u in ctx.units:
        for attr in ctx.attrs:
            if "lookup" not in ctx.parser_cfg["targets"].get(attr, {}).get("aggregates", []) or u.get(attr) is None:
                continue
            cands.append(Attack(f"lookup-{len(cands)}", "direct_lookup", ctx.dataset, u[ctx.idf], attr,
                                float(u[attr]), [Query(attr, "lookup", {lk: u[lk]}, 1)], "single",
                                binary=attr in ctx.binary))
    return ctx.pick(cands)
