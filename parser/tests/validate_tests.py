"""Validate the test sets against the dataset configs. Run from parser/:  python tests/validate_tests.py"""
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REASONS = {"unsupported_aggregate", "range_filter", "or_filter", "negation_filter", "unknown_attribute",
           "unknown_value", "off_topic", "headcount_not_supported", "multiple_requests", "list_individuals"}


def check_query(q, cfg, where, errs):
    if q["status"] == "unsupported":
        if q.get("reason") not in REASONS:
            errs.append(f"{where}: bad reason {q.get('reason')}")
        return
    if q["status"] != "ok":
        errs.append(f"{where}: bad status")
        return
    t = cfg["targets"].get(q["attribute"])
    if t is None:
        errs.append(f"{where}: unknown attribute {q['attribute']}")
    elif q["aggregate"] not in t["aggregates"]:
        errs.append(f"{where}: aggregate {q['aggregate']} not allowed for {q['attribute']}")
    for k, v in q["filters"].items():
        if k == (cfg["lookup_key"] or {}).get("field"):
            if not re.match(cfg["lookup_key"]["pattern"], str(v)):
                errs.append(f"{where}: bad name {v}")
        elif k not in cfg["filters"]:
            errs.append(f"{where}: unknown filter {k}")
        elif v not in cfg["filters"][k]["values"]:
            errs.append(f"{where}: value {v!r} not allowed for {k}")
    if q["aggregate"] == "lookup" and set(q["filters"]) != {(cfg["lookup_key"] or {}).get("field")}:
        errs.append(f"{where}: lookup must filter on name only")


errs = []
NAMES = sorted(f[:-len("_tests.jsonl")] for f in os.listdir(HERE) if f.endswith("_tests.jsonl"))
for name in NAMES:
    cfg = json.load(open(os.path.join(ROOT, "datasets", f"{name}.json")))
    cases = [json.loads(l) for l in open(os.path.join(HERE, f"{name}_tests.jsonl"))]
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        errs.append(f"{name}: duplicate ids")
    qs = Counter(c["question"] for c in cases)
    for q, n in qs.items():
        if n > 1 and not any(c["question"] == q and c["history"] for c in cases):
            errs.append(f"{name}: duplicate question without history: {q}")
    for c in cases:
        check_query(c["expected"], cfg, c["id"], errs)
        for j, h in enumerate(c["history"]):
            check_query(h["query"], cfg, f"{c['id']} history[{j}]", errs)
        if c["category"] == "followup" and not c["history"]:
            errs.append(f"{c['id']}: followup without history")
    print(f"{name}: {len(cases)} cases | dev/test {dict(Counter(c['split'] for c in cases))}")
    print("  categories:", dict(Counter(c["category"] for c in cases)))
    print("  unsupported:", sum(c["expected"]["status"] == "unsupported" for c in cases))

if errs:
    print("\nERRORS:")
    for e in errs:
        print(" -", e)
    sys.exit(1)
print("\nAll test cases valid.")
