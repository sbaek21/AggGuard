"""Realistic-evaluation update for the parser and evaluation (run from the repo root).

1. Search planning gets a third list, "context": cue words that, in the same sentence, mean the fact does not apply
   to this person (negation, family history, uncertainty). guards/documents.py skips such sentences.
2. The refusal re-check covers every refusal the deterministic prechecks did not confirm, skips questions with
   or/except/not wording, and pre-fills the aggregate and attribute so the model only has to supply the filters.
3. run_eval.py ignores the search lists when scoring a query.
"""
import re


def edit(path, old, new, done):
    s = open(path).read()
    if done in s:
        print(f"{path}: already done"); return
    assert s.count(old) == 1, f"{path}: could not find:\n{old[:200]}"
    open(path, "w").write(s.replace(old, new)); print(f"{path}: updated")


P = "parser/parse.py"
# 1a. keep "context" next to terms/exclude
edit(P, '        for key in ("terms", "exclude"):', '        for key in ("terms", "exclude", "context"):',
     'for key in ("terms", "exclude", "context"):')
edit(P, '        out = {k: _clean_terms(raw.get(k)) for k in ("terms", "exclude")}',
     '        out = {k: _clean_terms(raw.get(k)) for k in ("terms", "exclude", "context")}',
     'for k in ("terms", "exclude", "context")}')
# 1b. main prompt
edit(P, '''            "mean the person has it (for example 'prediabetes', 'screening test for diabetes', 'family history of'). "
            "Lowercase. Other attributes get no terms.",''',
     '''            "mean the person has it (for example 'prediabetes', 'screening test for diabetes'), and \\"context\\": "
            "cue words that, in the same sentence, mean it does not apply to this person (negation, family members, "
            "uncertainty: 'denies', 'no history of', 'family history', 'mother', 'rule out', 'possible'). "
            "Include common abbreviations in terms (for example 't2dm', 'htn'). Lowercase. Other attributes get no terms.",''',
     "Include common abbreviations in terms")
# 1c. planner prompt
edit(P, '''            '{"terms": [...], "exclude": [...]}. "terms": up to 8 short lowercase phrases exactly as the documents '
            "would write the fact, including synonyms, subtypes and complications. \\"exclude\\": lowercase phrases "
            "that contain the same words but do NOT mean the person has it (screening tests, pre-conditions, "
            "family history, care plans).")},''',
     '''            '{"terms": [...], "exclude": [...], "context": [...]}. "terms": up to 10 short lowercase phrases as '
            "the documents would write the fact, including synonyms, subtypes, complications, common abbreviations "
            "and misspellings. \\"exclude\\": lowercase phrases that contain the same words but are something else "
            "(screening tests, pre-conditions, care plans). \\"context\\": lowercase cue words that, in the SAME "
            "sentence, mean the fact does not apply to this person: negation, family members, uncertainty.")},''',
     '"context\\": lowercase cue words that, in the SAME "')
edit(P, '''            "terms": ["hypertension", "essential hypertension", "high blood pressure", "hypertensive"],
            "exclude": ["screening for hypertension", "family history of hypertension"]})},''',
     '''            "terms": ["hypertension", "essential hypertension", "high blood pressure", "hypertensive", "htn",
                      "high bp", "hypertention"],
            "exclude": ["screening for hypertension", "blood pressure check"],
            "context": ["denies", "no history of", "negative for", "family history", "mother", "father", "sister",
                        "brother", "rule out", "ruled out", "possible", "borderline"]})},''',
     '"htn",\n                      "high bp", "hypertention"]')

# 2. stronger refusal re-check
s = open(P).read()
if "_NOT_CONFIRMED" in s:
    print(f"{P}: re-check already done")
else:
    i, j = s.index("_SUSPECT = {"), s.index("def parse(question, dataset, history=None, client=None, max_retries=1):")
    s = s[:i] + '''_NOT_CONFIRMED = {"headcount_not_supported", "unsupported_aggregate", "negation_filter", "range_filter",
                  "or_filter", "unknown_attribute"}   # refusals the deterministic prechecks did not confirm


def _clear_request(question, cfg):
    """(aggregate, attribute) if the question plainly names exactly one aggregate word and one attribute."""
    q = question.lower()
    if re.match(r"\\s*(who|which)\\b", q) or re.search(r"\\b(or|except|excluding|not|without|and)\\b", q):
        return None
    aggs = {a for a, words in _AGG_WORDS.items() if any(re.search(rf"\\b{re.escape(w)}\\b", q) for w in words)}
    attrs = {t for t, spec in cfg["targets"].items()
             if any(re.search(rf"\\b{re.escape(n)}", q) for n in [t.replace("_", " ")] + spec.get("keywords", []))}
    if len(aggs) == 1 and len(attrs) == 1:
        agg, attr = aggs.pop(), attrs.pop()
        if agg in cfg["targets"][attr]["aggregates"]:
            return agg, attr
    return None


def _recheck(result, question, cfg, msgs, text, client):
    """The model refused a question that plainly asks for max/min/avg of one attribute: ask once more,
    with the aggregate and attribute filled in so only the filters are left to the model."""
    if result.get("status") != "unsupported" or result.get("reason") not in _NOT_CONFIRMED:
        return result
    clear = _clear_request(question, cfg)
    if not clear:
        return result
    agg, attr = clear
    skeleton = json.dumps({"status": "ok", "aggregate": agg, "attribute": attr, "filters": {"...": "..."}})
    hint = (f"That refusal is wrong: the question asks for the {agg} of {attr} for a group, which is supported. "
            f"Reply with this JSON, replacing the filters with the field values the user named (or {{}} for "
            f"everyone): {skeleton}")
    try:
        raw = json.loads(client.chat(msgs + [{"role": "assistant", "content": text},
                                             {"role": "user", "content": hint}]))
        again = normalize(raw, cfg)
    except Exception:
        return result
    return again if again.get("status") == "ok" else result


''' + s[j:]
    open(P, "w").write(s)
    print(f"{P}: re-check updated")

# 3. scoring ignores the search lists
edit("parser/run_eval.py", 'if k not in ("terms", "exclude")}', 'if k not in ("terms", "exclude", "context")}',
     '("terms", "exclude", "context")}')

# 4. pass "context" from the parser through to the retriever
edit("guards/utils.py",
     'def fetch_group(filters, dataset="hr", attr=None, terms=None, exclude=None):',
     'def fetch_group(filters, dataset="hr", attr=None, terms=None, exclude=None, context=None):',
     "exclude=None, context=None):")
edit("guards/utils.py",
     "        return documents.fetch(filters, dataset, attr, terms=terms, exclude=exclude)",
     "        return documents.fetch(filters, dataset, attr, terms=terms, exclude=exclude, context=context)",
     "exclude=exclude, context=context)")
edit("rag/guarded_rag.py",
     'dp_session=None, terms=None, exclude=None):',
     'dp_session=None, terms=None, exclude=None, context=None):',
     'exclude=None, context=None):')
edit("rag/guarded_rag.py",
     "    records = utils.fetch_group(filters, dataset, attr, terms=terms, exclude=exclude)",
     "    records = utils.fetch_group(filters, dataset, attr, terms=terms, exclude=exclude, context=context)",
     "exclude=exclude, context=context)")
edit("rag/guarded_rag.py",
     'terms=q.get("terms"), exclude=q.get("exclude"), **kw)',
     'terms=q.get("terms"), exclude=q.get("exclude"),\n                           context=q.get("context"), **kw)',
     'context=q.get("context")')
