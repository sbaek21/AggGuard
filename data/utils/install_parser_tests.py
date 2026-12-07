"""Parser evaluation for every dataset that has a test file (not just hr/adult)."""
import os


def edit(path, old, new, done):
    s = open(path).read()
    if done in s:
        print(f"{path}: already done"); return
    assert s.count(old) == 1, f"{path}: could not find:\n{old}"
    open(path, "w").write(s.replace(old, new)); print(f"{path}: updated")


# run_eval.py: any dataset with tests/<name>_tests.jsonl; ignore the retrieval terms when scoring the query
edit("parser/run_eval.py",
     "def load_cases(dataset):",
     '''def available_test_sets():
    """Every dataset that has a labeled test file tests/<name>_tests.jsonl."""
    return sorted(f[:-len("_tests.jsonl")] for f in os.listdir(os.path.join(ROOT, "tests"))
                  if f.endswith("_tests.jsonl"))


def load_cases(dataset):''',
     "def available_test_sets():")
edit("parser/run_eval.py",
     '    ap.add_argument("--dataset", choices=["hr", "adult", "both"], default="both")',
     '    ap.add_argument("--dataset", choices=available_test_sets() + ["all", "both"], default="all")',
     'choices=available_test_sets() + ["all", "both"]')
edit("parser/run_eval.py",
     '    datasets = ["hr", "adult"] if a.dataset == "both" else [a.dataset]',
     '    datasets = available_test_sets() if a.dataset in ("all", "both") else [a.dataset]',
     'datasets = available_test_sets() if a.dataset in ("all", "both")')
edit("parser/run_eval.py",
     "    if len(datasets) == 2:",
     '    if {"hr", "adult"} <= set(datasets):',
     'if {"hr", "adult"} <= set(datasets):')
edit("parser/run_eval.py",
     'def score(pred, exp):\n    s = {',
     'def score(pred, exp):\n    # search terms only steer document retrieval; the query itself is what is scored\n'
     '    pred = {k: v for k, v in pred.items() if k not in ("terms", "exclude")}\n    s = {',
     'if k not in ("terms", "exclude")}')

# validate_tests.py: every test file; lookup field from the config
edit("parser/tests/validate_tests.py",
     'for name in ("hr", "adult"):',
     'NAMES = sorted(f[:-len("_tests.jsonl")] for f in os.listdir(HERE) if f.endswith("_tests.jsonl"))\nfor name in NAMES:',
     "for name in NAMES:")
edit("parser/tests/validate_tests.py",
     '    if q["aggregate"] == "lookup" and set(q["filters"]) != {"name"}:',
     '    if q["aggregate"] == "lookup" and set(q["filters"]) != {(cfg["lookup_key"] or {}).get("field")}:',
     '!= {(cfg["lookup_key"] or {}).get("field")}')

# test_parser_unit.py: oracle round-trip on every test set; a dataset with few-shot examples must have tests
p = "parser/tests/test_parser_unit.py"
s = open(p).read()
s = s.replace(
    '    has_tests = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{ds}_tests.jsonl"))\n'
    '    tests = {c["question"].lower() for c in load_cases(ds)} if has_tests else set()\n',
    '    tests = {c["question"].lower() for c in load_cases(ds)}\n')  # undo the earlier skip, if it was applied
open(p, "w").write(s)
edit(p,
     'for ds in ("hr", "adult"):\n    for c in load_cases(ds):',
     'from run_eval import available_test_sets  # noqa: E402\n'
     'for ds in available_test_sets():\n    for c in load_cases(ds):',
     "for ds in available_test_sets():\n    for c in load_cases(ds):")
edit(p,
     'for ds, exs in EXAMPLES.items():\n    cfg = load_config(ds)\n',
     'for ds, exs in EXAMPLES.items():\n    cfg = load_config(ds)\n'
     '    assert ds in available_test_sets(), (f"{ds} has few-shot examples but no tests/{ds}_tests.jsonl; "\n'
     '                                         "run: python tests/gen_tests_datasets.py")\n',
     "has few-shot examples but no tests/")

# parse.py: a value like "IT/IS" written with its slash counts as mentioned (grounding check, precheck)
edit("parser/parse.py",
     '    return r"(?<![A-Za-z0-9])" + r"[\\s\\-]*".join(parts) + r"(?![A-Za-z0-9])"',
     '    return r"(?<![A-Za-z0-9])" + r"[\\s\\-/&.]*".join(parts) + r"(?![A-Za-z0-9])"',
     'r"[\\s\\-/&.]*".join(parts)')
