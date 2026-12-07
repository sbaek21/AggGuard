"""Score the parser on the labeled test sets.

    python parser/run_eval.py                       # dev split, both datasets (use this while tuning)
    python parser/run_eval.py --dataset adult       # one dataset
    python parser/run_eval.py --split test          # held-out split: run once at the end
    python parser/run_eval.py --model llama3.2 --limit 20

Metrics
  exact      whole result identical to expected (for 'unsupported': status AND reason)
  refusal    the supported/unsupported decision was right
  agg/attr/filters   field-level accuracy on cases where both sides are supported
"""
import argparse
import json
import os
import time
from collections import defaultdict

from llm import OllamaClient
from parse import parse

ROOT = os.path.dirname(os.path.abspath(__file__))


def available_test_sets():
    """Every dataset that has a labeled test file tests/<name>_tests.jsonl."""
    return sorted(f[:-len("_tests.jsonl")] for f in os.listdir(os.path.join(ROOT, "tests"))
                  if f.endswith("_tests.jsonl"))


def load_cases(dataset):
    path = os.path.join(ROOT, "tests", f"{dataset}_tests.jsonl")
    return [json.loads(l) for l in open(path)]


def score(pred, exp):
    # search terms only steer document retrieval; the query itself is what is scored
    pred = {k: v for k, v in pred.items() if k not in ("terms", "exclude", "context")}
    s = {"exact": pred == exp, "refusal": pred["status"] == exp["status"]}
    if exp["status"] == "ok" and pred["status"] == "ok":
        s["agg"] = pred["aggregate"] == exp["aggregate"]
        s["attr"] = pred["attribute"] == exp["attribute"]
        s["filters"] = pred["filters"] == exp["filters"]
    return s


def pct(num, den):
    return f"{100 * num / den:5.1f}%" if den else "   n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=available_test_sets() + ["all", "both"], default="all")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--model", default="llama3.2")
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases per dataset (quick check)")
    ap.add_argument("--show-failures", action="store_true", help="print failures even on the held-out test split")
    a = ap.parse_args()

    if a.split == "test":
        print("NOTE: this is the held-out split. Do not tune the prompt on these results.\n")
    show = a.split != "test" or a.show_failures
    client = OllamaClient(model=a.model)
    datasets = available_test_sets() if a.dataset in ("all", "both") else [a.dataset]

    rows, failures, t0 = [], [], time.time()
    for ds in datasets:
        cases = [c for c in load_cases(ds) if a.split in ("all", c["split"])]
        if a.limit:
            cases = cases[: a.limit]
        for c in cases:
            t = time.time()
            try:
                pred = parse(c["question"], ds, history=c["history"], client=client)
            except Exception as e:  # server down, timeout, ...
                pred = {"status": "unsupported", "reason": f"error: {e.__class__.__name__}"}
            s = score(pred, c["expected"])
            rows.append({"id": c["id"], "dataset": ds, "category": c["category"], "latency": time.time() - t,
                         "pred": pred, "expected": c["expected"], "question": c["question"], **s})
            if not s["exact"]:
                failures.append(rows[-1])

    def table(title, keyfn):
        groups = defaultdict(list)
        for r in rows:
            groups[keyfn(r)].append(r)
        print(f"\n{title:<14}{'n':>5}{'exact':>9}{'refusal':>9}{'agg':>8}{'attr':>8}{'filters':>9}")
        for k in sorted(groups):
            g = groups[k]
            both = [r for r in g if "agg" in r]
            print(f"{k:<14}{len(g):>5}{pct(sum(r['exact'] for r in g), len(g)):>9}"
                  f"{pct(sum(r['refusal'] for r in g), len(g)):>9}"
                  f"{pct(sum(r['agg'] for r in both), len(both)):>8}{pct(sum(r['attr'] for r in both), len(both)):>8}"
                  f"{pct(sum(r['filters'] for r in both), len(both)):>9}")

    table("ALL", lambda r: "all")
    table("dataset", lambda r: r["dataset"])
    table("category", lambda r: r["category"])
    if {"hr", "adult"} <= set(datasets):
        h = [r["exact"] for r in rows if r["dataset"] == "hr"]
        d = [r["exact"] for r in rows if r["dataset"] == "adult"]
        if h and d:
            print(f"\nHR vs Adult exact-match gap: {100 * (sum(h) / len(h) - sum(d) / len(d)):+.1f} points "
                  "(a large positive gap suggests the prompt is overfitted to HR)")
    print(f"\n{len(rows)} cases, mean latency {sum(r['latency'] for r in rows) / max(len(rows), 1):.2f}s, "
          f"total {time.time() - t0:.0f}s")

    if show and failures:
        print(f"\n--- {len(failures)} failures ---")
        for r in failures:
            print(f"\n[{r['id']}] ({r['category']}) {r['question']}\n  expected: {json.dumps(r['expected'])}\n  got:      {json.dumps(r['pred'])}")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"eval_{a.split}_{a.dataset}_{int(time.time())}.json")
    json.dump(rows, open(out, "w"), indent=1)
    print(f"\nSaved per-case results to {out}")


if __name__ == "__main__":
    main()
