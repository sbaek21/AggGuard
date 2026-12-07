"""Parser: a second, focused LLM call plans the search terms when the main reply has none.

Llama 3.2 (3B) tends to drop extra keys from a long multi-task prompt, so the terms get their own short prompt
that does only that. The result is cached per (dataset, attribute) so each attribute costs one extra call.
"""


def edit(path, old, new, done):
    s = open(path).read()
    if done in s:
        print(f"{path}: already done"); return
    assert s.count(old) == 1, f"{path}: could not find:\n{old}"
    open(path, "w").write(s.replace(old, new)); print(f"{path}: updated")


PLANNER = '''_TERM_CACHE = {}


def plan_terms(attr, cfg, client):
    """Focused LLM call: the phrases that show `attr` in this dataset's documents, and look-alikes to ignore."""
    key = (cfg["dataset"], attr)
    if key in _TERM_CACHE:
        return _TERM_CACHE[key]
    meaning = cfg["targets"].get(attr, {}).get("meaning", attr)
    msgs = [
        {"role": "system", "content": (
            "You plan a keyword search over free-text documents. Given a fact to look for, reply with JSON only: "
            '{"terms": [...], "exclude": [...]}. "terms": up to 8 short lowercase phrases exactly as the documents '
            "would write the fact, including synonyms, subtypes and complications. \\"exclude\\": lowercase phrases "
            "that contain the same words but do NOT mean the person has it (screening tests, pre-conditions, "
            "family history, care plans).")},
        {"role": "user", "content": "Documents: clinical visit notes. Fact: hypertension (high blood pressure)."},
        {"role": "assistant", "content": json.dumps({
            "terms": ["hypertension", "essential hypertension", "high blood pressure", "hypertensive"],
            "exclude": ["screening for hypertension", "family history of hypertension"]})},
        {"role": "user", "content": f"Documents: {cfg.get('description') or cfg['dataset']}. Fact: {attr} ({meaning})."},
    ]
    try:
        raw = json.loads(client.chat(msgs))
        out = {k: _clean_terms(raw.get(k)) for k in ("terms", "exclude")}
    except Exception:          # no usable reply: retrieval falls back to the dataset's rule
        out = {"terms": [], "exclude": []}
    out = {k: v for k, v in out.items() if v}
    if out.get("terms"):
        _TERM_CACHE[key] = out
    return out


def parse(question, dataset, history=None, client=None, max_retries=1):'''

edit("parser/parse.py",
     "def parse(question, dataset, history=None, client=None, max_retries=1):",
     PLANNER,
     "def plan_terms(attr, cfg, client):")
edit("parser/parse.py",
     "            if not bad:\n                return result\n",
     "            if not bad:\n"
     "                if result[\"status\"] == \"ok\" and result[\"attribute\"] in _flag_attrs(cfg) and \"terms\" not in result:\n"
     "                    result.update(plan_terms(result[\"attribute\"], cfg, client))\n"
     "                return result\n",
     "result.update(plan_terms(")
