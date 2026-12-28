"""Offline demo of the AggGuard rules on toy data. No database or LLM needed.

    python examples/demo.py

Each attack runs twice: with no guard, then with R1-R4 (k = 5, l = 2) in a fresh session.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "guards"))
import rules  # noqa: E402
from query_audit import QueryAuditor  # noqa: E402

K, ELL = 5, 2


def person(i, salary, leave):
    return {"entity_id": i, "salary": salary, "leave": leave}


# Ten engineers average $150k; the nine in Austin average $145k. Id 0 is the only one elsewhere.
ENGINEERING = [person(0, 195_000, 0)] + [person(i, 145_000, i % 2) for i in range(1, 10)]
SUPPORT = [person(i, 90_000, 1) for i in range(20, 26)]      # all six are on leave


def ask(auditor, records, attr, op):
    """Apply the rules in the pipeline's order; return (released value or None, reason)."""
    if auditor:
        ok, why = rules.check_all(records, "leave", K, ELL)
        people = rules.distinct_entities(records)
        if ok:
            ok, why = auditor.check(attr, op, people)
        if not ok:
            return None, why
        auditor.record(attr, op, people)
    total = sum(r[attr] for r in records)
    return (total / len(records) if op == "avg" else total), ""


ATTACKS = [
    ("Small cell", [("Average salary of the one-person team?", ENGINEERING[:1], "salary", "avg")]),
    ("Differencing", [("Average salary in Engineering?", ENGINEERING, "salary", "avg"),
                      ("Average salary in Engineering in Austin?", ENGINEERING[1:], "salary", "avg")]),
    ("Homogeneity", [("How many people in Support are on leave?", SUPPORT, "leave", "count")]),
]


def main():
    for name, questions in ATTACKS:
        print(f"\n{name}")
        for guarded in (False, True):
            auditor = QueryAuditor(K) if guarded else None
            print("  AggGuard" if guarded else "  No guard")
            answers = []
            for text, records, attr, op in questions:
                value, why = ask(auditor, records, attr, op)
                answers.append(value)
                shown = f"REFUSED ({why})" if value is None else (f"${value:,.0f}" if attr == "salary" else f"{value} of {len(records)}")
                print(f"    Q: {text}\n    A: {shown}")
            if name == "Differencing" and None not in answers:
                print(f"    -> 10 x {answers[0]:,.0f} - 9 x {answers[1]:,.0f} = ${10 * answers[0] - 9 * answers[1]:,.0f}, the salary of the one engineer outside Austin")


if __name__ == "__main__":
    main()
