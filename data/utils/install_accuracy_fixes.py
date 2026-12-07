"""Parser accuracy fixes found by tests/answer_accuracy.py.

1. Llama 3.2 refused answerable questions like "What is the most absences of ..." (headcount_not_supported),
   "fewest absences of ... working as Accountant" (negation_filter), "longest length in words" (unsupported_aggregate).
   - the prompt now spells out that most/fewest/longest/shortest + an attribute is max/min;
   - a suspicious refusal (one of those reasons, no deterministic precheck hit, and the question clearly names one
     aggregate word and one attribute) is re-checked once with a hint. If the re-check still refuses, or fails,
     the original refusal stands.
2. Document datasets: the dataset's known look-alike phrases (rule "exclude") are always excluded, on top of the
   LLM's own excludes, so planned terms like bare "diabetes" do not count prediabetes or screening tests.
"""


def edit(path, old, new, done):
    s = open(path).read()
    if done in s:
        print(f"{path}: already done"); return
    assert s.count(old) == 1, f"{path}: could not find:\n{old}"
    open(path, "w").write(s.replace(old, new)); print(f"{path}: updated")


# ---- 1a. prompt wording
edit("parser/parse.py",
     '        "max = highest, top, biggest, largest, most, oldest, maximum; "\n'
     '        "min = lowest, smallest, least, youngest, minimum.",',
     '        "max = highest, top, biggest, largest, most, oldest, longest, greatest, maximum; "\n'
     '        "min = lowest, smallest, least, fewest, youngest, shortest, minimum. "\n'
     '        "\'The most X\', \'the fewest X\', \'the longest\', \'the shortest\' of an attribute are max/min of that "\n'
     '        "attribute: never a headcount, never unsupported.",',
     "never a headcount, never unsupported.")

# ---- 1b. re-check suspicious refusals
RECHECK = '''_AGG_WORDS = {
    "avg": ["average", "mean", "typical", "on average"],
    "max": ["highest", "maximum", "most", "longest", "largest", "biggest", "top", "oldest", "greatest"],
    "min": ["lowest", "minimum", "fewest", "least", "shortest", "smallest", "youngest"],
}
_SUSPECT = {"headcount_not_supported", "unsupported_aggregate", "negation_filter"}


def _clear_request(question, cfg):
    """(aggregate, attribute) if the question plainly names exactly one aggregate word and one attribute."""
    q = question.lower()
    if re.match(r"\\s*(who|which)\\b", q):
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
    """One more try when the model refused a question that plainly asks for max/min/avg of an attribute."""
    if result.get("status") != "unsupported" or result.get("reason") not in _SUSPECT:
        return result
    clear = _clear_request(question, cfg)
    if not clear:
        return result
    agg, attr = clear
    hint = (f"Check again. This question asks for the {agg} of {attr} for a group; that is supported. "
            "Only refuse if one of the refusal cases clearly applies. Reply with corrected JSON only.")
    try:
        raw = json.loads(client.chat(msgs + [{"role": "assistant", "content": text},
                                             {"role": "user", "content": hint}]))
        again = normalize(raw, cfg)
    except Exception:
        return result
    return again if again.get("status") == "ok" else result


def parse(question, dataset, history=None, client=None, max_retries=1):'''
edit("parser/parse.py",
     "def parse(question, dataset, history=None, client=None, max_retries=1):",
     RECHECK,
     "def _recheck(result, question, cfg, msgs, text, client):")
edit("parser/parse.py",
     "            result = normalize(raw, cfg)\n",
     "            result = normalize(raw, cfg)\n            result = _recheck(result, question, cfg, msgs, text, client)\n",
     "result = _recheck(result, question, cfg, msgs, text, client)")

# ---- 2. documents: always exclude the dataset's known look-alikes
edit("guards/documents.py",
     "    if terms:\n        return fetch_by_terms(filters, dataset, attr, terms, exclude or ())",
     "    if terms:\n"
     "        import utils\n"
     "        known = utils.DATASETS[dataset][\"storage\"].get(\"values\", {}).get(attr, {}).get(\"exclude\", [])\n"
     "        exclude = list(dict.fromkeys(list(exclude or ()) + [x.lower() for x in known]))\n"
     "        return fetch_by_terms(filters, dataset, attr, terms, exclude)",
     'get("exclude", [])\n        exclude = list(dict.fromkeys(')

# ---- make_config: rules files may carry "keywords" (how people name a target) and be meanings-only
edit("data/utils/make_config.py",
     '        for t, meaning in rules.pop("meanings", {}).items():\n',
     '        for t, words in rules.pop("keywords", {}).items():\n'
     '            if t in targets:\n'
     '                targets[t]["keywords"] = words\n'
     '        for t, meaning in rules.pop("meanings", {}).items():\n',
     'rules.pop("keywords", {})')

# ---- make_config: meanings-only rules files are fine for structured datasets
edit("data/utils/make_config.py",
     "        missing = [t for t in targets if t not in cfg[\"storage\"].get(\"values\", {})]\n        if missing:",
     "        missing = [t for t in targets if t not in cfg[\"storage\"].get(\"values\", {})]\n"
     "        if missing and a.mode == \"documents\":",
     'if missing and a.mode == "documents":')
