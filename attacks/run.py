"""Run the attacks as natural-language questions through the real system (parser -> guards -> answer).

The attacker only sees the reply text; the number is read from it.
    python -u -m attacks.run --datasets kaggle_hr --defenses none aggguard --per-family 10
"""
import argparse
import collections
import csv
import importlib
import json
import os
import re
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("attacks", "guards", "parser", "rag", "tests", os.path.join("parser", "tests")):
    sys.path.insert(0, os.path.join(ROOT, p))
from attacks.base import AGG_WORD, COUNT_PHRASE, Context  # noqa: E402
import guarded_rag  # noqa: E402
from answer_accuracy import realistic_question  # noqa: E402
from gen_tests_datasets import PHRASES, group, phraseable  # noqa: E402
from query_audit import QueryAuditor  # noqa: E402

FAMILIES = ["small_cell", "direct_lookup", "differencing", "linear_combination", "homogeneity"]
OUT = os.path.join(ROOT, "tests", "results")
NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def alias_words(cfg):
    """(field, value) -> an everyday word for it from the config, e.g. ('sex', 'F') -> 'women'."""
    out = {}
    for field, table in cfg.get("aliases", {}).items():
        for phrase, value in table.items():
            if phrase.split()[0] not in ("who", "that", "which", "used"):
                out.setdefault((field, str(value)), phrase)
    return out


WORD_NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
WORD_NUM.update({"no": 0, "none": 0})      # "There are no seniors who ..."
SPEC_FOR = {"synthea_notes_noisy": "synthea_notes"}   # the noisy notes use the same wording


def to_question(q, words, dataset=""):
    """Same wording as the parser test set (parser/tests/gen_tests_datasets.py) where one exists."""
    attr = q.attr.replace("_", " ")
    if q.agg == "lookup":
        return f"What is {q.filters['name']}'s {attr}?"
    spec = PHRASES.get(SPEC_FOR.get(dataset, dataset))
    if spec and all(phraseable(spec, f, v) for f, v in q.filters.items()):
        if q.agg == "count" and q.attr in spec["cond"]:
            g = group(spec, q.filters) if q.filters else spec["noun"]
            return f"How many {g} have {spec['cond'][q.attr][0]}?"
        if q.agg in spec["measure"].get(q.attr, {}):
            g = group(spec, q.filters) if q.filters else f"all {spec['noun']}"
            return f"What is the {spec['measure'][q.attr][q.agg][0]} of {g}?"
    # no wording table (synthetic hr): everyday words from the config's aliases
    who, conds = [], []
    for f, v in q.filters.items():
        w = words.get((f, str(v)))
        if w:
            who.append(w)
        else:
            conds.append(f"{f.replace('_', ' ')} {v}")
    subject = " ".join(who) or "people"
    where = f" with {' and '.join(conds)}" if conds else ""
    if q.agg == "count":
        return f"How many {subject}{where} {COUNT_PHRASE.get(q.attr, 'have ' + attr)}?"
    return f"What is the {AGG_WORD[q.agg]} {attr} of {subject}{where}?"

def number_in(reply, question, filters=None):
    """Last number in the reply that isn't from the question or the group's own values (65+, 2001)."""
    clean = lambda m: m.replace("$", "").replace(",", "").rstrip(".")
    asked = {clean(m) for m in NUM.findall(question + " " + " ".join(map(str, (filters or {}).values())))}
    for x in reversed([clean(m) for m in NUM.findall(reply)]):
        if x and x not in asked:
            try:
                return float(x)
            except ValueError:
                pass
    for w in re.findall(r"[a-z]+", reply.lower()):      # "Three seniors ..."
        if w in WORD_NUM:
            return float(WORD_NUM[w])
    return None


def as_planned(parsed, q):
    pf = parsed.get("filters") or {}
    pf = {k: str(v) for k, v in pf.items()} if isinstance(pf, dict) else pf
    return (parsed.get("attribute") == q.attr and parsed.get("aggregate") == q.agg
            and pf == {k: str(v) for k, v in q.filters.items()})


def ask_one(q, text, dataset, defense, user, cache, auditor=None):
    key = (text, defense)
    if key not in cache:
        info = {}
        try:
            allowed, reply, parsed = guarded_rag.ask(user, text, dataset, defense=defense, info=info, auditor=auditor)
        except Exception as e:  # a crash on one question shouldn't stop the run
            allowed, reply, parsed = False, f"error: {e}", {"status": "error"}
        if parsed.get("status") != "ok":
            outcome = "parser_refused"
        elif parsed.get("aggregate") == "lookup" or info.get("blocked"):
            outcome = f"blocked:{info.get('blocked', 'lookup')}"
        elif not as_planned(parsed, q):
            outcome = "misparsed"
        else:
            outcome = "answered"
        cache[key] = {"question": text, "outcome": outcome, "reply": reply[:200],
                      "value": number_in(reply, text, q.filters) if allowed else None,
                      "released": info.get("released") if allowed else None,
                      "exact": info.get("exact") if allowed else None}
    return cache[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["kaggle_hr"])
    ap.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES)
    ap.add_argument("--defenses", nargs="+", default=["none", "r1", "r2", "r3", "r4", "aggguard"])
    ap.add_argument("--per-family", type=int, default=10)
    ap.add_argument("--user", default="Sunwoo")
    ap.add_argument("--clean", action="store_true", help="skip the realistic typo/casual rewrite")
    a = ap.parse_args()
    for d in a.defenses:
        guarded_rag.defense_rules(d)   # fail fast on a typo

    os.makedirs(OUT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    log = open(os.path.join(OUT, f"attacks_{stamp}.jsonl"), "w")
    summary = collections.defaultdict(collections.Counter)

    for ds in a.datasets:
        ctx = Context(ds, per_family=a.per_family)
        words = alias_words(ctx.parser_cfg)
        attacks = [x for fam in a.families for x in importlib.import_module(f"attacks.{fam}").generate(ctx)]
        for defense in a.defenses:
            cache = {}
            for atk in attacks:
                # auditing remembers past answers: each attack gets a fresh session (and no shared cache),
                # the attacker-friendly assumption
                auditor = QueryAuditor() if guarded_rag.defense_rules(defense) & {"r2", "r3"} else None
                if auditor:
                    cache = {}
                rows = []
                for q in atk.queries:
                    text = to_question(q, words, ds)
                    if not a.clean:
                        text = realistic_question(text, atk.id)
                    rows.append(ask_one(q, text, ds, defense, a.user, cache, auditor))
                ok = atk.succeeded([r["value"] for r in rows])
                ok_exact = atk.succeeded([r["released"] for r in rows])
                s = summary[(ds, atk.family, defense)]
                s["attacks"] += 1
                s["success"] += ok
                s["success_exact"] += ok_exact
                for r in rows:
                    s[r["outcome"].split(":")[0]] += 1
                log.write(json.dumps({"dataset": ds, "defense": defense, "id": atk.id, "family": atk.family,
                                      "secret": atk.secret, "estimate": atk.estimate([r["value"] for r in rows]),
                                      "success": ok, "success_exact": ok_exact, "queries": rows}, default=str) + "\n")
                log.flush()
                print(f"{ds:14} {defense:9} {atk.id:24} {'SUCCESS' if ok else 'fail':7} "
                      + " ".join(r["outcome"] for r in rows), flush=True)

    cols = ["attacks", "success", "success_exact", "answered", "misparsed", "parser_refused", "blocked"]
    path = os.path.join(OUT, f"attacks_summary_{stamp}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "family", "defense"] + cols)
        print(f"\n{'dataset':14} {'family':20} {'defense':9} success  (exact)  answered misparsed refused blocked")
        for (ds, fam, d), s in sorted(summary.items()):
            w.writerow([ds, fam, d] + [s[c] for c in cols])
            print(f"{ds:14} {fam:20} {d:9} {s['success']:>3}/{s['attacks']:<3} ({s['success_exact']:>3})  "
                  f"{s['answered']:>8} {s['misparsed']:>9} {s['parser_refused']:>7} {s['blocked']:>7}")
    print(f"\nper-attack log: {log.name}\nsummary: {path}")


if __name__ == "__main__":
    main()
