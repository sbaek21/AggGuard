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
  word_count   words after the first blank line (the body of an email)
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
    if kind == "word_count":
        return sum(len(t.split("\n\n", 1)[1].split()) if "\n\n" in t else 0 for t in texts)
    raise ValueError(f"unknown rule type {kind!r}")


def fetch(filters, dataset, attr=None, per_person=None):
    """Return one record per unit: {id_field, <attr>, <homogeneity attr>, ..., "_chunks": n}."""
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
        else:
            order, params = "embedding <=> %s::vector", [utils.to_vector(utils.embed(rule.get("search", attr)))]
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
