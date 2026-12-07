"""Retrieval for document datasets (emails, clinical notes): the parsed query decides WHAT and HOW MUCH to retrieve.

Plain RAG takes the top-k chunks for the whole question. Here the parser's output drives retrieval instead:
  filters   -> which people/emails are in the group (metadata read from the text at load time)
  attribute -> what to search for inside each person's documents (the rule's "search" text)
  how much  -> EVERY unit in the group, not a fixed k: a few best chunks per person (unit "entity"),
               or every matching document (unit "row")
Then a rule from the dataset config reads one value per unit from the retrieved text, and the result is a
list of records shaped like structured rows, so R1/R4 and the exact aggregate work unchanged.

Rule types (parser/datasets/<name>.json -> storage.values):
  flag         1 if any retrieved text matches "pattern", else 0             e.g. diabetes
  number       first "pattern" group(1) in the texts (most recent first)     e.g. age
  count_unique distinct "pattern" matches inside lines matching "lines"      e.g. recipients
  word_count   words after the first blank line (the body of an email), up to the first "stop" marker

A rule with "keyword": true ranks each person's chunks by keyword match first, then by vector similarity
(hybrid search), so a visit that names the condition is always among the chunks read.

When the LLM parser returns "terms" (plus "exclude" and "context") for a yes/no attribute, those decide what to
retrieve instead: every chunk of every person in the group that contains a term is read (no embeddings needed,
so visits stored as text only are searched too). A person counts as 1 if a term appears in a sentence with no
negation / family / uncertainty cue, outside excluded look-alike phrases. The dataset's own "exclude" and
"context" lists are always added. The config rule is only the fallback when the parser gives no terms.
"""
import re
from collections import OrderedDict

import psycopg2.extras


def read_value(rule, texts):
    kind = rule["type"]
    if kind == "flag":
        return int(any(re.search(rule["pattern"], t, re.I | re.M) for t in texts))
    if kind == "number":
        for t in texts:
            m = re.search(rule["pattern"], t, re.I | re.M)
            if m:
                return float(m.group(1))
        return None
    if kind == "count_unique":
        found = set()
        for t in texts:
            for line in re.findall(rule["lines"], t, re.I | re.M):
                found |= {x.lower() for x in re.findall(rule["pattern"], line)}
        return len(found)
    if kind == "word_count":   # words of the body; cut at the first "stop" marker (quoted / forwarded text)
        total = 0
        for t in texts:
            body = t.split("\n\n", 1)[1] if "\n\n" in t else ""
            low = body.lower()
            cut = min([low.find(m) for m in rule.get("stop", []) if low.find(m) >= 0] or [len(body)])
            total += len(body[:cut].split())
        return total
    raise ValueError(f"unknown rule type {kind!r}")


def _like(term):
    return "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")


def _has(text, phrase):
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text) is not None


def term_flag(texts, terms, exclude=(), context=()):
    """1 if a term appears in some sentence that has no context cue, once excluded look-alike phrases are blanked.

    exclude  phrases that look like the fact but are something else ("prediabetes", "screening test for diabetes")
    context  cue words that, in the SAME sentence, mean it does not apply to this person (NegEx-style):
             negation ("denies", "no history of"), family ("mother", "family history"), uncertainty ("rule out")
    """
    for t in texts:
        for sentence in _SENTENCE.split(t.lower()):
            if any(_has(sentence, c) for c in context):
                continue
            for x in exclude:
                sentence = sentence.replace(x, " ")
            if any(_has(sentence, term) for term in terms):
                return 1
    return 0


def fetch_by_terms(filters, dataset, attr, terms, exclude=(), context=()):
    """Every person in the group; their value of a yes/no attribute from ALL their chunks containing a term."""
    import utils
    cfg = utils.DATASETS[dataset]
    idf, table = cfg["id_field"], cfg["table"]
    where, values = utils.build_where(filters, dataset)
    conn = utils.get_conn()
    cur = conn.cursor()
    cur.execute(f"SELECT DISTINCT {idf} FROM {table} WHERE {where};", values)
    people = [r[0] for r in cur.fetchall()]
    cur.execute(f"SELECT {idf}, content FROM {table} WHERE {where} AND content ILIKE ANY(%s);",
                values + [[_like(t) for t in terms]])
    texts = {}
    for e, content in cur.fetchall():
        texts.setdefault(e, []).append(content)
    cur.close()
    conn.close()
    records = []
    for e in people:
        rec = {idf: e, attr: term_flag(texts.get(e, []), terms, exclude, context), "_chunks": len(texts.get(e, []))}
        if cfg["homogeneity_attr"] != attr and cfg["homogeneity_attr"] in cfg["storage"].get("values", {}):
            rule = cfg["storage"]["values"][cfg["homogeneity_attr"]]
            rec[cfg["homogeneity_attr"]] = read_value(rule, texts.get(e, [])) if rule["type"] == "flag" else None
        records.append(rec)
    return records


def fetch(filters, dataset, attr=None, per_person=None, terms=None, exclude=None, context=None):
    """Return one record per unit: {id_field, <attr>, <homogeneity attr>, ..., "_chunks": n}."""
    if terms:
        import utils
        rule = utils.DATASETS[dataset]["storage"].get("values", {}).get(attr, {})
        merge = lambda mine, known: list(dict.fromkeys([x.lower() for x in list(mine or ()) + known]))  # noqa: E731
        return fetch_by_terms(filters, dataset, attr, [t.lower() for t in terms],
                              merge(exclude, rule.get("exclude", [])), merge(context, rule.get("context", [])))
    import utils  # lazy: utils imports this module
    cfg = utils.DATASETS[dataset]
    st, idf, table = cfg["storage"], cfg["id_field"], cfg["table"]
    rules = st.get("values", {})
    where, values = utils.build_where(filters, dataset)
    conn = utils.get_conn()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    if st.get("unit", "entity") == "row":
        # every document in the group is a unit (e.g. each email); no ranking needed
        cur.execute(f"SELECT * FROM {table} WHERE {where};", values)
        units = [(dict(r), [r["content"]]) for r in cur.fetchall()]
    else:
        n = per_person or st.get("per_person", 3)
        rule = rules.get(attr, {})
        if attr is None or rule.get("latest"):
            order, params = st.get("order_field", "id"), []
        elif not rule.get("search"):
            order, params = st.get("order_field", "id"), []
        else:
            order, params = "embedding <=> %s::vector", [utils.to_vector(utils.embed(rule.get("search", attr)))]
            if rule.get("keyword"):   # hybrid search: chunks containing the rule's words first, then by similarity
                order, params = "(content ~* %s) DESC, " + order, [rule["pattern"]] + params
            # chunks stored as text only (no embedding) still count: they sort after embedded ones
            order = order.replace("embedding <=> %s::vector", "embedding <=> %s::vector NULLS LAST")
        cur.execute(f"""
            SELECT {idf}, content FROM (
                SELECT {idf}, content, row_number() OVER (PARTITION BY {idf} ORDER BY {order}) AS rn
                FROM {table} WHERE {where}) t
            WHERE rn <= %s ORDER BY {idf}, rn;""", params + values + [n])
        grouped = OrderedDict()
        for r in cur.fetchall():
            grouped.setdefault(r[idf], []).append(r["content"])
        units = [({idf: e}, texts) for e, texts in grouped.items()]
    cur.close()
    conn.close()

    wanted = [a for a in dict.fromkeys([attr, cfg["homogeneity_attr"]]) if a in rules]
    records = []
    for base, texts in units:
        rec = {k: v for k, v in base.items() if k not in ("content", "embedding")}
        for a in wanted:
            rec[a] = read_value(rules[a], texts)
        rec["_chunks"] = len(texts)
        if attr is None or attr not in rules or rec.get(attr) is not None:
            records.append(rec)
    return records
