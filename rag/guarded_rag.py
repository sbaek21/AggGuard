"""Guarded RAG demo: ACL -> fetch group from Postgres -> R1 + R4 -> exact aggregate -> Ollama phrases it.

The LLM never sees the records: it only gets the approved number (or nothing, on a refusal).

Usage:
    python rag/guarded_rag.py --user Sunwoo --attr salary --op avg dept=Engineering office=Austin
    python rag/guarded_rag.py --user Muskan --attr salary --op avg dept=Engineering office=Austin
    python rag/guarded_rag.py --user Sunwoo --attr salary --op avg team=T00
    python rag/guarded_rag.py --user Sunwoo --attr leave  --op count team=T04

The filters are given directly for now. Person B's LLM parser will produce the same
(attr, op, filters) from a natural-language question and plug in where parse_args is used.
"""
import argparse
import os
import sys

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "guards"))
import acl    # noqa: E402
import rules  # noqa: E402
import utils  # noqa: E402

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


def answer(user, attr, op, filters, question=None, k=5, ell=2, dataset="hr"):
    """Run the full guarded pipeline. Returns (allowed, text)."""
    # 1. Access control: who is asking?
    ok, why = acl.check_access(acl.Session(user=user))
    if not ok:
        return False, f"Refused. {why}"

    # 2. Fetch the subset of records for the group from Postgres
    records = utils.fetch_group(filters, dataset)
    if not records:
        return False, "No records match that group."

    # 3. Disclosure rules R1 (small group) + R4 (l-diversity)
    cfg = utils.DATASETS[dataset]
    ok, why = rules.check_all(records, cfg["homogeneity_attr"], k=k, ell=ell, id_field=cfg["id_field"])
    if not ok:
        return False, f"Refused. This answer could reveal an individual ({why})."

    # 4. Exact aggregate in code, 5. LLM phrases only the approved number
    value = aggregate(records, attr, op)
    question = question or f"What is the {op} {attr} for {filters}?"
    return True, phrase(question, attr, op, filters, value)


def main():
    p = argparse.ArgumentParser(description="Guarded RAG demo")
    p.add_argument("--user", required=True, help="who is asking (from the session)")
    p.add_argument("--attr", required=True, choices=utils.DATASETS["hr"]["sensitive"])
    p.add_argument("--op", required=True, choices=OPS)
    p.add_argument("--question", default=None, help="optional original question text")
    p.add_argument("filters", nargs="*", help="group filters, e.g. dept=Engineering office=Austin")
    a = p.parse_args()
    filters = utils.parse_filters(a.filters)
    allowed, text = answer(a.user, a.attr, a.op, filters, a.question)
    print(f"user={a.user}  {a.op}({a.attr})  filters={filters}")
    print("ANSWER:" if allowed else "BLOCKED:", text)


if __name__ == "__main__":
    main()