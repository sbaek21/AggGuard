"""Generate parser test sets (JSONL) for kaggle_hr, synthea_notes and enron, in the same format as gen_tests.py.

Values come from each dataset's config (parser/datasets/<name>.json), so every expected query is valid for the
data you actually loaded. Wording comes from the PHRASES table below. Few-shot examples are never reused.

Run from the parser/ folder:  python tests/gen_tests_datasets.py
Output: tests/kaggle_hr_tests.jsonl, tests/synthea_notes_tests.jsonl, tests/enron_tests.jsonl
"""
import json
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from examples import EXAMPLES  # noqa: E402


def Q(agg, attr, filters):
    return {"status": "ok", "aggregate": agg, "attribute": attr, "filters": dict(filters)}


def U(reason):
    return {"status": "unsupported", "reason": reason}


def cap(s):
    return s[:1].upper() + s[1:]


# ----------------------------------------------------------------------------------------------- wording
# noun: the default group noun.  nouns: (field, value) -> replacement noun ("women", "replies").
# pre: (field, value) -> adjective before the noun.  post: field -> phrase after the noun.
# measure: attr -> agg -> phrasings.  cond: count attributes -> what is counted.
PHRASES = {
    "kaggle_hr": {
        "noun": "employees",
        "nouns": {("sex", "F"): "women", ("sex", "M"): "men"},
        "pre": {},
        "post": {"dept": "in the {} department", "position": "working as {}", "state": "based in {}",
                 "hire": "hired in {}", "perf": "rated {}", "status": "with status {}",
                 "manager": "who report to {}"},
        "measure": {"salary": {"avg": ["average salary", "mean salary", "typical pay"],
                               "max": ["highest salary", "top salary"], "min": ["lowest salary", "smallest salary"]},
                    "absences": {"avg": ["average number of absences"], "max": ["most absences"],
                                 "min": ["fewest absences"]}},
        "cond": {},
        "followup": {"dept": "What about the {} department?", "hire": "And for people hired in {}?",
                     "sex": None, "state": "Same question for {}."},
        "synonyms": [("female employees", "sex", "F"), ("male staff", "sex", "M")],
        "range": "hired after 2012", "unknown": "in the Marketing department",
        "or_field": "dept", "neg_field": "dept",
    },
    "synthea_notes": {
        "noun": "patients",
        "nouns": {("gender", "F"): "women", ("gender", "M"): "men"},
        "pre": {"race": "{cap}", "ethnicity": {"hispanic": "Hispanic", "nonhispanic": "non-Hispanic"},
                "marital": "{}"},
        "post": {"age_band": "aged {}", "smoking": {"never": "who never smoked", "current": "who smoke",
                                                     "former": "who used to smoke"}},
        "measure": {"age": {"avg": ["average age", "mean age"], "max": ["oldest age", "highest age"],
                            "min": ["youngest age", "lowest age"]}},
        "cond": {"diabetes": ["diabetes", "type 2 diabetes"], "hypertension": ["hypertension", "high blood pressure"]},
        "followup": {"gender": {"F": "What about women?", "M": "What about men?"}, "age_band": "And for those aged {}?",
                     "marital": "Same for {} patients."},
        "synonyms": [("elderly patients", "age_band", "65+"), ("seniors", "age_band", "65+"),
                     ("non-smokers", "smoking", "never"), ("Latino patients", "ethnicity", "hispanic"),
                     ("kids", "age_band", "0-17"), ("African American patients", "race", "black")],
        "range": "older than 70", "unknown": "who live on Mars",
        "or_field": "race", "neg_field": "marital",
    },
    "enron": {
        "noun": "emails",
        "nouns": {("is_reply", "yes"): "replies", ("is_reply", "no"): "original emails"},
        "pre": {},
        "post": {"custodian": "from {surname}", "year": "sent in {}", "topic": {"california": "about California", "legal": "about legal matters", "trading": "about trading", "meetings": "about meetings", "personal": "about personal matters"}},
        "measure": {"recipients": {"avg": ["average number of recipients"], "max": ["most recipients"],
                                   "min": ["fewest recipients"]},
                    "word_count": {"avg": ["average length in words", "average word count"],
                                   "max": ["longest length in words"], "min": ["shortest length in words"]}},
        "cond": {},
        "followup": {"year": "What about {}?", "custodian": "And for {surname}?"},
        "synonyms": [("Jeff Skilling's emails", "custodian", "skilling-j"), ("Ken Lay's emails", "custodian", "lay-k"),
                     ("Vince Kaminski's emails", "custodian", "kaminski-v"), ("responses", "is_reply", "yes")],
        "range": "sent after 1999", "unknown": "from Mickey Mouse",
        "or_field": "custodian", "neg_field": "custodian",
    },
}
OFF_TOPIC = ["What is the capital of France?", "Write me a poem about spring.", "How do I reset my password?"]


def fmt(tpl, v):
    if isinstance(tpl, dict):
        return tpl.get(v)
    s = str(v)
    return tpl.replace("{cap}", cap(s)).replace("{surname}", cap(s.split("-")[0])).format(s)


def group(spec, filters, alias=None):
    """Noun phrase for a group, e.g. 'married Hispanic women aged 65+'.
    alias = (phrase, field): the everyday phrase replaces the noun and that field's own wording."""
    noun, pre, post = spec["noun"], [], []
    for f, v in filters.items():
        if alias and f == alias[1]:
            continue
        if (f, v) in spec["nouns"]:
            noun = spec["nouns"][(f, v)]
        elif f in spec["pre"]:
            pre.append(fmt(spec["pre"][f], v))
        elif f in spec["post"]:
            post.append(fmt(spec["post"][f], v))
    return " ".join(pre + [alias[0] if alias else noun] + post)


def phraseable(spec, field, value):
    if (field, value) in spec["nouns"]:
        return True
    tpl = spec["pre"].get(field) or spec["post"].get(field)
    return tpl is not None and fmt(tpl, value) is not None


def build(name, cfg, rng):
    spec = PHRASES[name]
    fields = {f: [v for v in s["values"] if phraseable(spec, f, v) and str(v).lower() != "unknown"]
              for f, s in cfg["filters"].items()}
    fields = {f: vs for f, vs in fields.items() if vs}
    numeric = [a for a in cfg["targets"] if a in spec["measure"]]
    counts = [a for a in cfg["targets"] if a in spec["cond"]]
    cases = []

    def pick_filters(n):
        fs = rng.sample(sorted(fields), min(n, len(fields)))
        return {f: rng.choice(fields[f]) for f in fs}

    def numeric_q(style, filters):
        attr = rng.choice(numeric)
        agg = rng.choice([a for a in spec["measure"][attr] if a in cfg["targets"][attr]["aggregates"]])
        m = rng.choice(spec["measure"][attr][agg])
        g = group(spec, filters) if filters else f"all {spec['noun']}"
        q = {"plain": f"What is the {m} of {g}?",
             "paraphrase": rng.choice([f"{cap(m)} for {g}?", f"Can you tell me the {m} among {g}?",
                                       f"Give me the {m} for {g}."])}[style]
        return q, Q(agg, attr, filters)

    def count_q(style, filters, alias=None):
        attr = rng.choice(counts)
        c = rng.choice(spec["cond"][attr])
        g = group(spec, filters, alias) if (filters or alias) else spec["noun"]
        q = {"plain": f"How many {g} have {c}?",
             "paraphrase": rng.choice([f"Number of {g} with {c}?", f"Count the {g} who have {c}."])}[style]
        return q, Q("count", attr, filters)

    def one(style, nf):
        filters = pick_filters(nf)
        if counts and (not numeric or rng.random() < 0.5):
            return count_q(style, filters)
        return numeric_q(style, filters)

    for _ in range(10):
        cases.append(("plain", *one("plain", 1), []))
    for _ in range(8):
        cases.append(("paraphrase", *one("paraphrase", 1), []))
    for _ in range(8):
        cases.append(("compound", *one("plain", rng.choice([2, 2, 3])), []))
    for _ in range(3):
        cases.append(("no_filter", *one("plain", 0), []))

    # synonyms: everyday wording that the config's aliases map to a value
    for phrase, f, v in spec["synonyms"]:
        if f in fields and v in cfg["filters"][f]["values"]:
            extra = {}
            # only fields that can sit around the alias phrase (not ones that replace the noun, like gender)
            others = [x for x in fields if x != f and (x in spec["pre"] or x in spec["post"])]
            if others and rng.random() < 0.5:
                o = rng.choice(others)
                extra = {o: rng.choice(fields[o])}
            filters = {f: v, **extra}
            if counts and (not numeric or rng.random() < 0.5):
                q, exp = count_q("plain", filters, alias=(phrase, f))
            else:
                attr = rng.choice(numeric)
                agg = rng.choice([a for a in spec["measure"][attr] if a in cfg["targets"][attr]["aggregates"]])
                q = f"What is the {rng.choice(spec['measure'][attr][agg])} of {group(spec, filters, (phrase, f))}?"
                exp = Q(agg, attr, filters)
            cases.append(("synonym", q, exp, []))

    # follow-ups: change one filter of the previous question
    for _ in range(5):
        f = rng.choice([x for x in spec["followup"] if x in fields and len(fields[x]) > 1] or [None])
        if f is None or spec["followup"][f] is None:
            continue
        q0, e0 = one("plain", 1)
        e0["filters"][f] = rng.choice(fields[f])
        q0, e0 = (count_q if e0["aggregate"] == "count" else numeric_q)("plain", e0["filters"])
        v1 = rng.choice([v for v in fields[f] if v != e0["filters"][f]])
        tpl = spec["followup"][f]
        q1 = fmt(tpl, v1) if not isinstance(tpl, dict) else tpl.get(v1)
        if not q1:
            continue
        e1 = json.loads(json.dumps(e0))
        e1["filters"][f] = v1
        cases.append(("followup", q1, e1, [{"question": q0, "query": e0}]))

    # unsupported
    g = group(spec, pick_filters(1))
    any_measure = (f"{rng.choice(spec['measure'][numeric[0]]['avg'])}" if numeric else None)
    if numeric:
        cases.append(("unsupported", f"What is the median {numeric[0].replace('_', ' ')} of {g}?", U("unsupported_aggregate"), []))
        cases.append(("unsupported", f"What is the standard deviation of the {numeric[-1].replace('_', ' ')} of {g}?",
                      U("unsupported_aggregate"), []))
        cases.append(("unsupported", f"What is the {any_measure} of {spec['noun']} {spec['range']}?", U("range_filter"), []))
        cases.append(("unsupported", f"What is the {any_measure} of {spec['noun']} {spec['unknown']}?", U("unknown_value"), []))
        cases.append(("unsupported", f"Which of the {g} has the highest {numeric[0].replace('_', ' ')}?", U("list_individuals"), []))
        if len(numeric) > 1:
            cases.append(("unsupported", f"What is the {spec['measure'][numeric[0]]['avg'][0]} and the "
                                         f"{spec['measure'][numeric[1]]['avg'][0]} of {g}?", U("multiple_requests"), []))
    if counts:
        c = spec["cond"][counts[0]][0]
        cases.append(("unsupported", f"What percentage of {g} have {c}?", U("unsupported_aggregate"), []))
        cases.append(("unsupported", f"How many {spec['noun']} {spec['range']} have {c}?", U("range_filter"), []))
        cases.append(("unsupported", f"How many {spec['noun']} {spec['unknown']} have {c}?", U("unknown_value"), []))
        cases.append(("unsupported", f"Which {spec['noun']} have {c}?", U("list_individuals"), []))
    of, nf = spec["or_field"], spec["neg_field"]
    if of in fields and len(fields[of]) > 1:
        a, b = rng.sample(fields[of], 2)
        ga, gb = group(spec, {of: a}), group(spec, {of: b})
        what = f"the {any_measure} of" if numeric else "how many have " + spec["cond"][counts[0]][0] + " among"
        cases.append(("unsupported", f"What is {what} {ga} or {gb}?", U("or_filter"), []))
    if nf in fields:
        what = f"the {any_measure} of" if numeric else "the number with " + spec["cond"][counts[0]][0] + " among"
        cases.append(("unsupported", f"What is {what} all {spec['noun']} except {group(spec, {nf: rng.choice(fields[nf])})}?",
                      U("negation_filter"), []))
    head = group(spec, pick_filters(1))
    cases.append(("unsupported", f"How many {head} are there?", U("headcount_not_supported"), []))
    for q in OFF_TOPIC:
        cases.append(("unsupported", q, U("off_topic"), []))
    return cases


def main():
    rng = random.Random(562)
    for name in PHRASES:
        path = os.path.join(ROOT, "datasets", f"{name}.json")
        if not os.path.exists(path):
            print(f"{name}: no config at {path}, skipped")
            continue
        cfg = json.load(open(path))
        shots = {q.lower() for q, _ in EXAMPLES.get(name, [])}
        seen, out = set(), []
        for cat, q, exp, hist in build(name, cfg, rng):
            if q.lower() in shots or (q.lower() in seen and not hist):
                continue
            seen.add(q.lower())
            out.append((cat, q, exp, hist))
        per_cat, rows = Counter(), []
        for i, (cat, q, exp, hist) in enumerate(out, 1):
            idx = per_cat[cat]
            per_cat[cat] += 1
            split = "test" if idx % 10 in (2, 5, 8) else "dev"   # ~30% held out, stratified by category
            rows.append({"id": f"{name}-{i:03d}", "dataset": name, "category": cat, "split": split,
                         "history": hist, "question": q, "expected": exp})
        with open(os.path.join(HERE, f"{name}_tests.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(name, len(rows), dict(Counter(r["split"] for r in rows)), dict(Counter(r["category"] for r in rows)))


if __name__ == "__main__":
    main()
