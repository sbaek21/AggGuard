"""LLM parser: question (+ earlier turns) -> structured query JSON.

    python parser/parse.py --dataset hr "What is the average salary in Engineering?"

Output is either
  {"status": "ok", "aggregate": ..., "attribute": ..., "filters": {...}}
or
  {"status": "unsupported", "reason": ...}

The LLM proposes JSON; `normalize()` then maps aliases/casing to the canonical values in
datasets/<name>.json and validates everything. Nothing the LLM says reaches the database
without passing that check.
"""
import argparse
import difflib
import json
import os
import re

from examples import EXAMPLES
from llm import OllamaClient

ROOT = os.path.dirname(os.path.abspath(__file__))

REASONS = {
    "unsupported_aggregate": "median, sum, percentage, std-dev or any aggregate other than the allowed ones",
    "range_filter": "a numeric range or comparison (over 40, after 2022, 3 or above, more than 50 hours)",
    "or_filter": "alternatives for one field (Sales or Finance)",
    "negation_filter": "excluding values (everyone except X, not from Y)",
    "unknown_attribute": "asks about a column that does not exist",
    "unknown_value": "a filter value that does not exist in the data",
    "off_topic": "not a question about this table",
    "headcount_not_supported": "asks how many people are in a group (a plain headcount)",
    "multiple_requests": "asks for two different results at once",
    "list_individuals": "asks to list, name or identify individuals",
}

AGG_SYNONYMS = {"average": "avg", "mean": "avg", "maximum": "max", "highest": "max", "minimum": "min",
                "lowest": "min", "number": "count"}


def load_config(dataset):
    with open(os.path.join(ROOT, "datasets", f"{dataset}.json")) as f:
        return json.load(f)


def _canon(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# ----------------------------------------------------------------------------- prompt
def build_system_prompt(cfg):
    lines = [
        f"You convert a question about the '{cfg['dataset']}' table into a JSON query. Reply with JSON only.",
        "",
        "Supported question -> "
        '{"status": "ok", "aggregate": <aggregate>, "attribute": <attribute>, "filters": {<field>: <value>, ...}}',
        'Unsupported question -> {"status": "unsupported", "reason": <reason>}',
        "",
        "ATTRIBUTES (what is being computed) and their allowed aggregates:",
    ]
    for name, t in cfg["targets"].items():
        extra = f"  ({t['meaning']})" if t.get("meaning") else ""
        lines.append(f"- {name}: {', '.join(t['aggregates'])}{extra}")
    lines += ["", "FILTER FIELDS and their allowed values (use the value EXACTLY as written here):"]
    for name, f in cfg["filters"].items():
        lines.append(f"- {name}: {', '.join(str(v) for v in f['values'])}")
    lk = cfg.get("lookup_key")
    if lk:
        lines.append(f"- {lk['field']}: an employee id Emp000 to Emp239, any of them is valid "
                     "(only for aggregate 'lookup', alone, no other filters)")
    if cfg.get("aliases"):
        lines += ["", "WORDING HINTS (user wording -> allowed value):"]
        for field, m in cfg["aliases"].items():
            lines.append(f"- {field}: " + "; ".join(f"'{a}' -> {v}" for a, v in m.items()))
    lines += [
        "",
        "AGGREGATE WORDING: avg = average, mean, typical, on average, avg; "
        "max = highest, top, biggest, largest, most, oldest, longest, greatest, maximum; "
        "min = lowest, smallest, least, fewest, youngest, shortest, minimum. "
        "'The most X', 'the fewest X', 'the longest', 'the shortest' of an attribute are max/min of that "
        "attribute: never a headcount, never unsupported.",
        "",
        "RULES:",
        "- DEFAULT: answer with status ok. Questions like 'average X in Y', 'how many people in Y are on leave', "
        "'highest X for Y', 'minimum X of Y' are SUPPORTED. Only refuse when one of the refusal cases below clearly applies.",
        "- Filters are equality only and all must hold (AND). A question with no group has filters {}.",
        "- Each filter value the user mentions (department, office, team, level, year, gender, ...) becomes one filter. "
        "Map the user's wording to the allowed values (for example 'bachelor's degree' -> Bachelors).",
        "- 'How many ... are on leave' / 'how many ... earn over 50K' is a supported COUNT of the leave/income attribute, "
        "not a headcount. headcount_not_supported is ONLY for 'how many people are in X' with nothing else being counted.",
        "- The aggregates are avg (average/mean), max (highest/most), min (lowest/least), count, lookup. "
        "unsupported_aggregate is ONLY for other statistics (median, sum, total, percentage, standard deviation, mode).",
        "- Allowed values only fail to exist when the user names something NOT in the lists above "
        "(a team beyond the last one, a department or country that is not listed). T00, level 1, an id like Emp005 "
        "are all valid values: answer ok. unknown_value is never right when every value the user named is in the lists.",
        "- Asking what ONE named employee earns / whether they are on leave is a supported lookup. "
        "list_individuals is for asking WHICH or WHO (name or list people).",
        "- 'or', 'not', 'except', 'over/under/after/before/at least/or above' wording in a filter is a refusal "
        "(or_filter, negation_filter, range_filter); a plain value is not.",
        "- Every answer must be a COMPLETE standalone query. If the question is a follow-up "
        "('what about Sales?', 'same for Austin', 'in this occupation'), combine it with the earlier "
        "queries shown in the conversation, changing only what the user changed.",
        "",
        "REFUSAL CASES (return unsupported with exactly one of these reasons, otherwise answer ok):",
    ]
    flags = sorted(_flag_attrs(cfg))
    if flags:
        refusal = lines.pop()
        lines += [
            f"- This table is free-text documents. When the attribute is one of {', '.join(flags)} (a yes/no fact "
            "found in the text), ALSO return \"terms\": up to 8 short phrases exactly as the documents would write "
            "that fact, including synonyms, subtypes and complications (for example 'diabetes mellitus', 'type 2 "
            "diabetes', 'due to type 2 diabetes'), and \"exclude\": phrases that contain those words but do NOT "
            "mean the person has it (for example 'prediabetes', 'screening test for diabetes'), and \"context\": "
            "cue words that, in the same sentence, mean it does not apply to this person (negation, family members, "
            "uncertainty: 'denies', 'no history of', 'family history', 'mother', 'rule out', 'possible'). "
            "Include common abbreviations in terms (for example 't2dm', 'htn'). Lowercase. Other attributes get no terms.",
            "",
            refusal,
        ]
    for r, d in REASONS.items():
        lines.append(f"    {r}: {d}")
    return "\n".join(lines)


def build_messages(cfg, question, history=None):
    msgs = [{"role": "system", "content": build_system_prompt(cfg)}]
    for q, out in EXAMPLES.get(cfg["dataset"], []):
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": json.dumps(out)})
    for turn in history or []:
        msgs.append({"role": "user", "content": turn["question"]})
        msgs.append({"role": "assistant", "content": json.dumps(_public(turn["query"]))})
    msgs.append({"role": "user", "content": question})
    return msgs


def _public(q):
    return {k: v for k, v in q.items()}


# ------------------------------------------------------------------------ normalization
class NormError(Exception):
    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind, self.msg = kind, msg


def _match_value(field, raw, cfg):
    spec = cfg["filters"][field]
    values = spec["values"]
    if isinstance(values[0], int):  # level, hire
        m = re.search(r"\d+", str(raw))
        if m and int(m.group()) in values:
            return int(m.group())
        raise NormError("unknown_value", f"{field}={raw!r} is not one of {values}")
    if field == "team":
        m = re.fullmatch(r"\s*(?:team\s*)?t?\s*0*(\d{1,2})\s*", str(raw), flags=re.I)
        if m:
            cand = f"T{int(m.group(1)):02d}"
            if cand in values:
                return cand
            raise NormError("unknown_value", f"team {raw!r} does not exist")
    table = {_canon(v): v for v in values}
    key = _canon(raw)
    if key in table:
        return table[key]
    for alias, v in cfg.get("aliases", {}).get(field, {}).items():
        if _canon(alias) == key:
            return v
    close = difflib.get_close_matches(key, list(table), n=1, cutoff=0.85)
    if close:
        return table[close[0]]
    raise NormError("unknown_value", f"{field}={raw!r} is not an allowed value")


def _match_name(raw, cfg):
    lk = cfg["lookup_key"]
    m = re.search(r"(\d{1,3})", str(raw))
    cand = f"Emp{int(m.group(1)):03d}" if m else str(raw)
    if not re.match(lk["pattern"], cand):
        raise NormError("unknown_value", f"{raw!r} is not a valid employee id")
    return cand


def _flag_attrs(cfg):
    """Document datasets: attributes that are yes/no facts found in the text (rule type "flag")."""
    vals = (cfg.get("storage") or {}).get("values", {})
    return {a for a, r in vals.items() if r.get("type") == "flag"}


def _clean_terms(x, limit=10):
    if not isinstance(x, list):
        return []
    out = []
    for t in x:
        t = re.sub(r"\s+", " ", str(t)).strip().lower()
        if 3 <= len(t) <= 60 and t not in out:
            out.append(t)
    return out[:limit]


def normalize(raw, cfg):
    """Validate/normalize the LLM's JSON. Returns the canonical query, or raises NormError."""
    if not isinstance(raw, dict) or "status" not in raw:
        raise NormError("schema", "output must be a JSON object with a 'status' key")
    status = str(raw["status"]).lower()
    if status == "unsupported":
        reason = _canon(raw.get("reason", ""))
        for r in REASONS:
            if _canon(r) == reason:
                return {"status": "unsupported", "reason": r}
        return {"status": "unsupported", "reason": str(raw.get("reason", "unknown"))}
    if status != "ok":
        raise NormError("schema", "status must be 'ok' or 'unsupported'")
    for k in ("aggregate", "attribute", "filters"):
        if k not in raw:
            raise NormError("schema", f"missing key '{k}'")
    agg = str(raw["aggregate"]).lower().strip()
    agg = AGG_SYNONYMS.get(agg, agg)
    attr_key = _canon(raw["attribute"])
    attr = next((a for a in cfg["targets"] if _canon(a) == attr_key), None)
    if attr is None and attr_key in ("onleave", "leaves"):
        attr = "leave" if "leave" in cfg["targets"] else None
    if attr is None:
        raise NormError("schema", f"attribute {raw['attribute']!r} must be one of {list(cfg['targets'])}")
    if agg not in cfg["targets"][attr]["aggregates"]:
        raise NormError("schema", f"aggregate {agg!r} is not allowed for {attr}; "
                                  f"allowed: {cfg['targets'][attr]['aggregates']}")
    if not isinstance(raw["filters"], dict):
        raise NormError("schema", "filters must be an object")
    lk = (cfg.get("lookup_key") or {}).get("field")
    filters = {}
    for k, v in raw["filters"].items():
        key = next((f for f in cfg["filters"] if _canon(f) == _canon(k)), None)
        if key is not None:
            filters[key] = _match_value(key, v, cfg)
        elif lk and _canon(k) == _canon(lk):
            filters[lk] = _match_name(v, cfg)
        else:
            raise NormError("schema", f"unknown filter field {k!r}; allowed: {list(cfg['filters'])}")
    if agg == "lookup" and set(filters) != {lk}:
        raise NormError("schema", f"lookup needs exactly one filter: {lk}")
    if agg != "lookup" and lk in filters:
        raise NormError("schema", f"{lk} filter is only for lookup")
    out = {"status": "ok", "aggregate": agg, "attribute": attr, "filters": filters}
    if attr in _flag_attrs(cfg):
        for key in ("terms", "exclude", "context"):
            vals = _clean_terms(raw.get(key))
            if vals:
                out[key] = vals
    return out


# --------------------------------------------------------------------------- precheck
# Deterministic refusals on the question text, run BEFORE the LLM. They only look at wording, so they hold
# even if the model ignores the prompt rules.
_RANGE_RE = re.compile(
    r"\b(?:after|before|over|under|above|below|beyond|at\s+least|at\s+most|no\s+more\s+than|no\s+less\s+than|"
    r"more\s+than|less\s+than|greater\s+than|fewer\s+than|larger\s+than|smaller\s+than|older\s+than|"
    r"younger\s+than|higher\s+than|lower\s+than|bigger\s+than)\b"
    r"|\bor\s+(?:higher|above|lower|below|more|less|greater|older|younger|later|earlier|over|under)\b"
    r"|[<>]=?", re.I)
# Adult: "over / above / more than 50K" is the income>50K count, not a range on a column.
_INCOME_RE = re.compile(
    r"\b(?:over|above|more\s+than|greater\s+than|higher\s+than|exceeding)\s+\$?\s*50\s*(?:,\s*000|000|k)\b",
    re.I)
_NEGATION_RE = re.compile(
    r"\b(?:except(?:\s+for)?|excluding|exclude[sd]?|not\s+(?:from|in)|other\s+than|aside\s+from|"
    r"(?:anyone|everyone|everybody|anybody|all)\s+but)\b", re.I)


def _phrase_re(value):
    """Regex for a value that tolerates hyphen/space/case differences ('Self-emp-inc' ~ 'self emp inc')."""
    # apostrophes are optional/curly-tolerant: "bachelor's" ~ "bachelors" ~ "bachelor’s"
    parts = [re.sub(r"['’]", "['’]?", re.escape(p).replace("\\'", "'")) for p in
             re.split(r"[^A-Za-z0-9'’]+", str(value)) if p]
    return r"(?<![A-Za-z0-9])" + r"[\s\-/&.]*".join(parts) + r"(?![A-Za-z0-9])"


def _mentions(question, cfg):
    """[(start, end, field, value)] for every filter value (or alias) named in the question."""
    found = []
    for field, spec in cfg["filters"].items():
        if isinstance(spec["values"][0], int):
            continue
        phrases = {str(v): v for v in spec["values"]}
        for alias, v in cfg.get("aliases", {}).get(field, {}).items():
            phrases.setdefault(alias, v)
        for phrase, v in phrases.items():
            for m in re.finditer(_phrase_re(phrase), question, flags=re.I):
                found.append((m.start(), m.end(), field, v))
    if "team" in cfg["filters"]:
        for m in re.finditer(r"(?<![A-Za-z0-9])(?:team\s*)?T?\s*0*(\d{1,2})(?![A-Za-z0-9])", question, flags=re.I):
            if re.match(r"(?:team|t)", m.group(0), flags=re.I):
                found.append((m.start(), m.end(), "team", f"T{int(m.group(1)):02d}"))
    if "level" in cfg["filters"]:
        for m in re.finditer(r"\blevels?\s*(\d)\b", question, flags=re.I):
            found.append((m.start(), m.end(), "level", int(m.group(1))))
        for m in re.finditer(r"\blevels?\s*\d\b(?:\s*,\s*\d\b)*\s*,?\s*or\s+(\d)\b", question, flags=re.I):
            found.append((m.start(1), m.end(1), "level", int(m.group(1))))
    if "hire" in cfg["filters"]:
        for m in re.finditer(r"\b(20\d\d)\b", question):
            if int(m.group(1)) in cfg["filters"]["hire"]["values"]:
                found.append((m.start(), m.end(), "hire", int(m.group(1))))
    lk = cfg.get("lookup_key")
    if lk:
        for m in re.finditer(r"\bEmp\s*0*\d{1,3}\b", question, flags=re.I):
            found.append((m.start(), m.end(), lk["field"], m.group(0).lower()))
    found.sort(key=lambda t: (t[0], -(t[1] - t[0])))
    out = []
    for t in found:  # drop mentions inside a longer one
        if not out or t[0] >= out[-1][1]:
            out.append(t)
    return out


def _has_or_filter(question, cfg):
    ms = _mentions(question, cfg)
    for m in re.finditer(r"\bor\b", question, flags=re.I):
        left = [t for t in ms if t[1] <= m.start() and re.fullmatch(r"[\s,]*", question[t[1]:m.start()])]
        right = [t for t in ms if t[0] >= m.end() and re.fullmatch(r"\s*", question[m.end():t[0]])]
        if left and right:
            l, r = left[-1], right[0]
            if l[2] == r[2] and l[3] != r[3]:
                return True
    return False


_PEOPLE = r"(?:person|people|persons|employees?|individuals?|workers?|staff|members?|men|women|ones?)"
_LIST_RE = re.compile(
    # "which person/employee/people ..."
    r"\bwhich\s+" + _PEOPLE + r"\b"
    # a question that STARTS with "who", or "tell me who / show me who / find out who" (not "people who are ...")
    r"|(?:^|[.?!;]\s*)\W*who\b"
    r"|\b(?:tell|show|let)\s+(?:me|us)\s+who\b|\b(?:find|figure|work)\s+out\s+who\b|\bidentify\s+who\b"
    # list/name/show/... directly followed by every/everyone/all (the)/each
    r"|\b(?:list|name|show|display|enumerate|print|identify|give)(?:\s+(?:me|us))?\s+"
    r"(?:every(?:one|body)?|each|all(?:\s+of)?(?:\s+the)?)\b"
    # list/name the employees ...; a list of; names of
    r"|\b(?:list|name|enumerate)\s+(?:the\s+)?" + _PEOPLE + r"\b"
    r"|\b(?:a\s+)?list\s+of\b|\bnames?\s+of\b",
    re.I)


def precheck(question, cfg):
    """Return an unsupported query for range / negation / or-filter wording, else None."""
    if _LIST_RE.search(question):
        return {"status": "unsupported", "reason": "list_individuals"}
    q = question
    if cfg["dataset"] == "adult":
        q = _INCOME_RE.sub(" ", q)
    if _RANGE_RE.search(q):
        return {"status": "unsupported", "reason": "range_filter"}
    if _NEGATION_RE.search(question):
        return {"status": "unsupported", "reason": "negation_filter"}
    if _has_or_filter(question, cfg):
        return {"status": "unsupported", "reason": "or_filter"}
    return None


# ---------------------------------------------------------------------------- grounding
def _value_named(question, field, value, cfg):
    """True if the question names `value` for `field`: the value itself, an alias, or (team) a team number."""
    if field == "team":
        m = re.fullmatch(r"T(\d{2})", str(value))
        n = int(m.group(1)) if m else None
        return n is not None and re.search(
            rf"(?:team\s*0*{n}(?![0-9])|(?<![A-Za-z0-9])T\s*0*{n}(?![A-Za-z0-9]))", question, flags=re.I) is not None
    phrases = [str(value)] + [a for a, v in cfg.get("aliases", {}).get(field, {}).items() if v == value]
    for p in phrases:
        base = _phrase_re(p)[:-len(r"(?![A-Za-z0-9])")]  # allow a plural: Husbands, Doctorates
        if re.search(base + r"(?:s|es)?(?![A-Za-z0-9])", question, flags=re.I):
            return True
    return any(_typo_match(question, p) for p in phrases)


def _typo_match(question, phrase, cutoff=0.8, min_len=5):
    """The phrase appears in the question with a small typo: 'Autsin' ~ Austin, 'Software Enginering'.
    Words shorter than min_len must match exactly, so short values (F, T00, NYC) never match loosely."""
    want = re.findall(r"[a-z0-9]+", str(phrase).lower())
    words = re.findall(r"[a-z0-9]+", question.lower())
    if not want or not words:
        return False
    for i in range(len(words) - len(want) + 1):
        window = words[i:i + len(want)]
        ok = True
        for w, got in zip(want, window):
            if w == got or (got.endswith("s") and w == got[:-1]):
                continue
            if len(w) < min_len or difflib.SequenceMatcher(None, w, got).ratio() < cutoff:
                ok = False
                break
        if ok:
            return True
    return False


def ungrounded_filters(query, question, history, cfg):
    """String-valued filters the user never said: not in the question, no alias hit, not carried over from an
    earlier turn of this conversation. Numeric filters (level, hire) and employee ids are not checked."""
    carried = {(f, v) for t in history or [] for f, v in (t["query"].get("filters") or {}).items()}
    lk = (cfg.get("lookup_key") or {}).get("field")
    bad = []
    for f, v in query.get("filters", {}).items():
        if f == lk or isinstance(v, int):
            continue
        if not _value_named(question, f, v, cfg) and (f, v) not in carried:
            bad.append((f, v))
    return bad


# ----------------------------------------------------------------------------- parse
_TERM_CACHE = {}


def plan_terms(attr, cfg, client):
    """Focused LLM call: the phrases that show `attr` in this dataset's documents, and look-alikes to ignore."""
    key = (cfg["dataset"], attr)
    if key in _TERM_CACHE:
        return _TERM_CACHE[key]
    meaning = cfg["targets"].get(attr, {}).get("meaning", attr)
    msgs = [
        {"role": "system", "content": (
            "You plan a keyword search over free-text documents. Given a fact to look for, reply with JSON only: "
            '{"terms": [...], "exclude": [...], "context": [...]}. "terms": up to 10 short lowercase phrases as '
            "the documents would write the fact, including synonyms, subtypes, complications, common abbreviations "
            "and misspellings. \"exclude\": lowercase phrases that contain the same words but are something else "
            "(screening tests, pre-conditions, care plans). \"context\": lowercase cue words that, in the SAME "
            "sentence, mean the fact does not apply to this person: negation, family members, uncertainty.")},
        {"role": "user", "content": "Documents: clinical visit notes. Fact: hypertension (high blood pressure)."},
        {"role": "assistant", "content": json.dumps({
            "terms": ["hypertension", "essential hypertension", "high blood pressure", "hypertensive", "htn",
                      "high bp", "hypertention"],
            "exclude": ["screening for hypertension", "blood pressure check"],
            "context": ["denies", "no history of", "negative for", "family history", "mother", "father", "sister",
                        "brother", "rule out", "ruled out", "possible", "borderline"]})},
        {"role": "user", "content": f"Documents: {cfg.get('description') or cfg['dataset']}. Fact: {attr} ({meaning})."},
    ]
    try:
        raw = json.loads(client.chat(msgs))
        out = {k: _clean_terms(raw.get(k)) for k in ("terms", "exclude", "context")}
    except Exception:          # no usable reply: retrieval falls back to the dataset's rule
        out = {"terms": [], "exclude": []}
    out = {k: v for k, v in out.items() if v}
    if out.get("terms"):
        _TERM_CACHE[key] = out
    return out


_AGG_WORDS = {
    "avg": ["average", "mean", "typical", "on average"],
    "max": ["highest", "maximum", "most", "longest", "largest", "biggest", "top", "oldest", "greatest"],
    "min": ["lowest", "minimum", "fewest", "least", "shortest", "smallest", "youngest"],
}
_NOT_CONFIRMED = {"headcount_not_supported", "unsupported_aggregate", "negation_filter", "range_filter",
                  "or_filter", "unknown_attribute"}   # refusals the deterministic prechecks did not confirm


def _clear_request(question, cfg):
    """(aggregate, attribute) if the question plainly names exactly one aggregate word and one attribute."""
    q = question.lower()
    if re.match(r"\s*(who|which)\b", q) or re.search(r"\b(or|except|excluding|not|without|and)\b", q):
        return None
    aggs = {a for a, words in _AGG_WORDS.items() if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)}
    attrs = {t for t, spec in cfg["targets"].items()
             if any(re.search(rf"\b{re.escape(n)}", q) for n in [t.replace("_", " ")] + spec.get("keywords", []))}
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


def parse(question, dataset, history=None, client=None, max_retries=1):
    """Return a canonical query dict. `history` = [{"question":..., "query": {...}}, ...]."""
    cfg = load_config(dataset)
    refused = precheck(question, cfg)
    if refused:
        return refused
    client = client or OllamaClient()
    msgs = build_messages(cfg, question, history)
    last_err = "no output"
    for attempt in range(max_retries + 1):
        text = client.chat(msgs)
        try:
            raw = json.loads(text)
            result = normalize(raw, cfg)
            result = _recheck(result, question, cfg, msgs, text, client)
            bad = ungrounded_filters(result, question, history, cfg) if result["status"] == "ok" else []
            if not bad:
                if result["status"] == "ok" and result["attribute"] in _flag_attrs(cfg) and "terms" not in result:
                    result.update(plan_terms(result["attribute"], cfg, client))
                return result
            last_err = ("; ".join(f"{f}={v} is not mentioned in the question and does not match any known wording"
                                  for f, v in bad)
                        + ". Only use filter values the user actually named (or that carry over from earlier "
                          "questions). Drop invented filters")
        except json.JSONDecodeError:
            last_err = "reply was not valid JSON"
        except NormError as e:
            if e.kind == "unknown_value":  # a legitimate outcome, not a formatting slip
                return {"status": "unsupported", "reason": "unknown_value"}
            last_err = e.msg
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": f"That was invalid: {last_err}. Reply again with corrected JSON only."}]
    return {"status": "unsupported", "reason": "parse_failure"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--dataset", required=True,choices=sorted(f[:-5] for f in os.listdir(os.path.join(ROOT, "datasets")) if f.endswith(".json")))
    ap.add_argument("--model", default="llama3.2")
    a = ap.parse_args()
    print(json.dumps(parse(a.question, a.dataset, client=OllamaClient(model=a.model)), indent=2))
