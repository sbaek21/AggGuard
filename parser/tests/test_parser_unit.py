"""Offline checks of the parser plumbing (no Ollama needed): python tests/test_parser_unit.py (from parser/)"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from examples import EXAMPLES  # noqa: E402
from parse import load_config, normalize, parse, NormError  # noqa: E402
from run_eval import load_cases  # noqa: E402


class Fake:
    """Returns scripted replies; records the messages it was sent."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


def j(**kw):
    return json.dumps(kw)


# 1. an LLM that answers with exactly the expected JSON must score 100% through parse()
from run_eval import available_test_sets  # noqa: E402
for ds in available_test_sets():
    for c in load_cases(ds):
        got = parse(c["question"], ds, history=c["history"], client=Fake(json.dumps(c["expected"])))
        assert got == c["expected"], (c["id"], got, c["expected"])
print("oracle round-trip: all cases pass")

# 2. few-shot examples are valid and do not overlap the tests
for ds, exs in EXAMPLES.items():
    cfg = load_config(ds)
    assert ds in available_test_sets(), (f"{ds} has few-shot examples but no tests/{ds}_tests.jsonl; "
                                         "run: python tests/gen_tests_datasets.py")
    tests = {c["question"].lower() for c in load_cases(ds)}
    for q, out in exs:
        assert normalize(out, cfg) == out, (ds, q)
        assert q.lower() not in tests, f"few-shot leaks test question: {q}"
print("few-shot examples valid, no test leakage")

# 3. normalization of messy model output
hr, ad = load_config("hr"), load_config("adult")
assert normalize({"status": "ok", "aggregate": "Average", "attribute": "Salary",
                  "filters": {"Dept": "eng", "team": "T5", "level": "3", "gender": "women"}}, hr)["filters"] == \
    {"dept": "Engineering", "team": "T05", "level": 3, "gender": "F"}
assert normalize({"status": "ok", "aggregate": "lookup", "attribute": "salary", "filters": {"name": "Emp47"}}, hr)["filters"] == {"name": "Emp047"}
r = normalize({"status": "ok", "aggregate": "avg", "attribute": "hours-per-week",
               "filters": {"education": "bachelor's", "marital-status": "never been married", "native_country": "United States"}}, ad)
assert r["filters"] == {"education": "Bachelors", "marital_status": "Never-married", "native_country": "United-States"}, r
assert normalize({"status": "unsupported", "reason": "Range Filter"}, hr)["reason"] == "range_filter"
for bad in ({"status": "ok", "aggregate": "count", "attribute": "salary", "filters": {}},
            {"status": "ok", "aggregate": "avg", "attribute": "salary", "filters": {"age": 40}},
            {"status": "ok", "aggregate": "lookup", "attribute": "salary", "filters": {"dept": "Sales"}}):
    try:
        normalize(bad, hr)
        raise SystemExit(f"should have failed: {bad}")
    except NormError:
        pass
try:
    normalize({"status": "ok", "aggregate": "lookup", "attribute": "age", "filters": {}}, ad)
    raise SystemExit("adult has no lookup")
except NormError:
    pass
print("normalization ok")

# 4. retry on invalid JSON / invalid schema, then give up cleanly
f = Fake("not json", j(status="ok", aggregate="avg", attribute="salary", filters={"dept": "Sales"}))
assert parse("avg salary in Sales", "hr", client=f)["filters"] == {"dept": "Sales"} and len(f.calls) == 2
assert "invalid" in f.calls[1][-1]["content"]
f = Fake("nope", "still nope")
assert parse("q", "hr", client=f) == {"status": "unsupported", "reason": "parse_failure"}
f = Fake(j(status="ok", aggregate="avg", attribute="salary", filters={"dept": "Marketing"}))
assert parse("q", "hr", client=f) == {"status": "unsupported", "reason": "unknown_value"} and len(f.calls) == 1
print("retry / failure paths ok")

# 5. history is passed to the model as earlier turns
f = Fake(j(status="ok", aggregate="avg", attribute="salary", filters={"dept": "Sales"}))
parse("What about Sales?", "hr", history=[{"question": "avg salary in Eng?", "query": {"status": "ok", "aggregate": "avg", "attribute": "salary", "filters": {"dept": "Engineering"}}}], client=f)
msgs = f.calls[0]
assert msgs[-3]["content"] == "avg salary in Eng?" and "Engineering" in msgs[-2]["content"] and msgs[-1]["content"] == "What about Sales?"
print("history wiring ok")
print("\nALL UNIT CHECKS PASSED")
