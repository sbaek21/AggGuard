"""Offline checks for parse.precheck (no Ollama). Wording written from general phrasing, not from tests/*.jsonl."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from parse import load_config, precheck

CASES = [
    ("hr", "Average salary of staff hired before 2020?", "range_filter"),
    ("hr", "Mean pay for people at level 4 or higher", "range_filter"),
    ("hr", "Highest salary for anyone with less than 3 years", "range_filter"),
    ("hr", "How many people hired since... at least level 2 are on leave?", "range_filter"),
    ("hr", "Average salary in Finance except women", "negation_filter"),
    ("hr", "Lowest pay, excluding Remote", "negation_filter"),
    ("hr", "Average salary for people not from Seattle", "negation_filter"),
    ("hr", "Average salary of Design or Finance", "or_filter"),
    ("hr", "Max salary in Austin or NYC", "or_filter"),
    ("hr", "Average salary for team T03 or T04", "or_filter"),
    ("hr", "Average salary at level 2 or 3", "or_filter"),
    ("hr", "Average salary for Seattle or Remote workers in Sales", "or_filter"),
    ("hr", "Average salary of women or men", "or_filter"),
    ("adult", "Average age of people older than 50", "range_filter"),
    ("adult", "Average age, everyone but Husbands", "negation_filter"),
    ("adult", "Average hours of Sales or Tech-support workers", "or_filter"),
    ("adult", "Average age of Masters or Doctorate holders", "or_filter"),
    ("adult", "How many people over 40 earn above 50K?", "range_filter"),
    # must NOT be refused
    ("adult", "How many Masters holders earn over 50K?", None),
    ("adult", "How many people earn more than $50,000?", None),
    ("adult", "Count of Sales workers above 50K", None),
    ("hr", "Average salary of Design in NYC", None),
    ("hr", "Is Emp005 on leave or not?", None),
    ("hr", "Average salary of women in Sales or overall?", None),
    ("hr", "What is the overall average salary?", None),
    ("hr", "Highest salary for Finance in Austin", None),
    ("adult", "Average age of Not-in-family people", None),
    ("adult", "Average age of Self-emp-inc workers", None),
]
bad = 0
for ds, q, want in CASES:
    got = (precheck(q, load_config(ds)) or {}).get("reason")
    if got != want:
        bad += 1
        print(f"FAIL [{ds}] {q!r}: wanted {want}, got {got}")
print("precheck ok" if not bad else f"{bad} precheck failures")
sys.exit(1 if bad else 0)
