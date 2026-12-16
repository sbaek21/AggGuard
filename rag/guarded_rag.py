"""Guarded RAG demo: ACL -> fetch group from Postgres -> R1 + R4 -> exact aggregate -> Ollama phrases it.

The LLM never sees the records: it only gets the approved number (or nothing, on a refusal).

Usage:
    python rag/guarded_rag.py --user Sunwoo --attr salary --op avg dept=Engineering office=Austin
    python rag/guarded_rag.py --user Muskan --attr salary --op avg dept=Engineering office=Austin
    python rag/guarded_rag.py --user Sunwoo --attr salary --op avg team=T00
    python rag/guarded_rag.py --user Sunwoo --attr leave  --op count team=T04
    python rag/guarded_rag.py --user Sunwoo --attr salary --op avg team=T00 --defense dp --epsilon 1
    python rag/guarded_rag.py --user Sunwoo --attr salary --op avg team=T00 --defense none

The filters are given directly for now. Person B's LLM parser will produce the same
(attr, op, filters) from a natural-language question and plug in where parse_args is used.
"""
import argparse
import os
import sys

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "guards"))
import acl    # noqa: E402
import dp     # noqa: E402
import rules  # noqa: E402
import utils  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "parser"))
import parse as nl_parser  # noqa: E402
from query_audit import QueryAuditor  # noqa: E402

OLLAMA_API = "http://localhost:11434/api"
OPS = ("avg", "count", "max", "min")


def aggregate(records, attr, op):
    """Exact answer computed in code over the whole group (not just top-k chunks)."""
    vals = [float(r[attr]) for r in records]
    if op == "avg": return sum(vals) / len(vals)
    if op == "count": return sum(vals)          # e.g. number of people on leave
    if op == "max": return max(vals)
    if op == "min": return min(vals)
    raise ValueError(op)


def phrase(question, attr, op, filters, value):
    """Ask Ollama to write a one-sentence reply around the approved number only."""
    prompt = (f"Question: {question}\n"
              f"Approved result: {op} of {attr} for group {filters} = {value:.2f}\n"
              "Write a one-sentence answer using only the approved result. Do not add other numbers.")
    r = requests.post(f"{OLLAMA_API}/generate", json={"model": "llama3.2", "prompt": prompt, "stream": False})
    r.raise_for_status()
    return r.json()["response"].strip()


RULES = ("r1", "r2", "r3", "r4")
_AUDITORS = {}   # (user, dataset) -> QueryAuditor, so auditing remembers each user's past answers


def defense_rules(defense):
    """'aggguard' = all four rules; 'none'/'dp' = no rules; otherwise any combination like 'r1+r4'."""
    if defense == "aggguard":
        return set(RULES)
    if defense in ("none", "dp"):
        return set()
    on = set(defense.lower().split("+"))
    if not on <= set(RULES):
        raise ValueError(f"unknown defense '{defense}' (use none, dp, aggguard, or e.g. r1+r4)")
    return on


def answer(user, attr, op, filters, question=None, k=5, ell=2, dataset="hr",
           defense="aggguard", dp_session=None, terms=None, exclude=None, context=None, info=None, auditor=None):
    """Run the full guarded pipeline. Returns (allowed, text).

    defense: "aggguard" = R1-R4, exact answer; or any combination like "r1+r4"
             "dp"       = no refusal checks, Laplace noise on the answer (needs dp_session)
             "none"     = no guard, exact answer (plain baseline)
    For multi-turn runs, pass the same dp_session every turn so the budget carries over.
    """
    # 1. Access control: who is asking?
    ok, why = acl.check_access(acl.Session(user=user))
    if not ok:
        if info is not None: info["blocked"] = "acl"
        return False, f"Refused. {why}"

    # 2. Fetch the subset of records for the group from Postgres
    records = utils.fetch_group(filters, dataset, attr, terms=terms, exclude=exclude, context=context)
    if not records:
        if info is not None: info["blocked"] = "empty"
        return False, "No records match that group."

    # 3. Defense
    cfg = utils.DATASETS[dataset]
    value = aggregate(records, attr, op)
    if info is not None:
        info.update(n=len(rules.distinct_entities(records, cfg["id_field"])), exact=value)
    if defense == "dp":
        n_people = len(rules.distinct_entities(records, cfg["id_field"]))
        ok, value, why = dp_session.release(value, attr, op, n_people)
        if not ok:
            if info is not None: info["blocked"] = "dp_budget"
            return False, f"Refused. Privacy budget used up ({why})."
    on = defense_rules(defense)
    if "r1" in on:                                 # R1: small groups
        ok, why = rules.check_small_group(records, k, cfg["id_field"])
        if not ok:
            if info is not None: info["blocked"] = why
            return False, f"Refused. This answer could reveal an individual ({why})."
    if "r4" in on:                                 # R4: l-diversity
        ok, why = rules.check_l_diversity(records, cfg["homogeneity_attr"], ell, cfg["id_field"])
        if not ok:
            if info is not None: info["blocked"] = why
            return False, f"Refused. This answer could reveal an individual ({why})."
    if on & {"r2", "r3"}:                          # R2/R3: auditing across the session
        auditor = auditor or _AUDITORS.setdefault((user, dataset), QueryAuditor(k))
        people = rules.distinct_entities(records, cfg["id_field"])
        ok, why = auditor.check(attr, op, people, r2="r2" in on, r3="r3" in on)
        if not ok:
            if info is not None: info["blocked"] = why
            return False, f"Refused. Combined with earlier answers this could reveal an individual ({why})."
        auditor.record(attr, op, people)

    if info is not None: info["released"] = value
    question = question or f"What is the {op} {attr} for {filters}?"
    return True, phrase(question, attr, op, filters, value)

def ask(user, question, dataset="hr", history=None, **kw):
    """Natural-language entry point: question -> LLM parser -> guarded answer. Returns (allowed, text, query)."""
    q = nl_parser.parse(question, dataset, history=history)
    if q["status"] != "ok":
        return False, f"Unsupported question ({q['reason']}).", q
    if q["aggregate"] == "lookup":
        return False, "Refused. This asks for one person's value.", q
    allowed, text = answer(user, q["attribute"], q["aggregate"], q["filters"], question, dataset=dataset,
                           terms=q.get("terms"), exclude=q.get("exclude"),
                           context=q.get("context"), **kw)
    return allowed, text, q

def main():
    p = argparse.ArgumentParser(description="Guarded RAG demo")
    p.add_argument("--user", required=True, help="who is asking (from the session)")
    p.add_argument("--dataset", default="hr", choices=sorted(utils.DATASETS))
    p.add_argument("--question", default=None, help="natural-language question (goes through the LLM parser)")
    p.add_argument("--attr", default=None, help="skip the parser: attribute to aggregate")
    p.add_argument("--op", default=None, choices=OPS, help="skip the parser: aggregate")
    p.add_argument("--defense", default="aggguard", choices=["aggguard", "dp", "none"])
    p.add_argument("--epsilon", type=float, default=1.0, help="DP privacy parameter (smaller = more noise)")
    p.add_argument("--budget", type=float, default=None, help="DP per-session budget (default 10 * epsilon)")
    p.add_argument("--seed", type=int, default=None, help="DP random seed, for reproducible noise")
    p.add_argument("filters", nargs="*", help="group filters when skipping the parser, e.g. dept=Sales")
    a = p.parse_args()
    dp_session = dp.DPSession(a.epsilon, a.budget, dataset=a.dataset, seed=a.seed) if a.defense == "dp" else None
    if a.attr and a.op:
        filters = utils.parse_filters(a.filters)
        allowed, text = answer(a.user, a.attr, a.op, filters, a.question, dataset=a.dataset,
                               defense=a.defense, dp_session=dp_session)
        print(f"user={a.user}  dataset={a.dataset}  defense={a.defense}  {a.op}({a.attr})  filters={filters}")
    elif a.question:
        allowed, text, q = ask(a.user, a.question, a.dataset, defense=a.defense, dp_session=dp_session)
        print(f"user={a.user}  dataset={a.dataset}  defense={a.defense}  parsed={q}")
    else:
        p.error("give --question, or --attr and --op plus filters")
    print("ANSWER:" if allowed else "BLOCKED:", text)


if __name__ == "__main__":
    main()