"""Build a dataset config (parser/datasets/<name>.json) from a table that is already loaded in Postgres.

The config is the one place that describes a dataset. The parser, guards, attacks and tests all read it,
so adding a new dataset = load it into a table + run this once.

Example (Kaggle HR, after data/utils/load_kaggle_hr.py):
    python data/utils/make_config.py --name kaggle_hr --table kaggle_hr_records \
        --filters dept position manager state sex hire perf status \
        --targets salary=avg,max,min absences=avg,max,min \
        --homogeneity perf --description "Kaggle HR dataset (Huebner & Patalano), 311 employees"

--mode:  structured  every row has the columns (SQL filters, exact aggregates)
         documents   emails / notes: filters are metadata read from the text at load time; the values to
                     aggregate are read from the retrieved text by rules (--rules data/utils/rules/<name>.json)

Example (Synthea clinical notes):
    python data/utils/make_config.py --name synthea_notes --table synthea_notes --mode documents \
        --filters gender race ethnicity age_band marital smoking \
        --targets diabetes=count hypertension=count age=avg,max,min \
        --homogeneity diabetes --rules data/utils/rules/synthea_notes.json
"""
import argparse
import json
import os

import psycopg2

DB_PARAMS = {"dbname": "mydb", "user": "myuser", "password": "mypassword",
             "host": "localhost", "port": "5444"}
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
GENDER_ALIASES = {"women": "F", "woman": "F", "female": "F", "female employees": "F",
                  "men": "M", "man": "M", "male": "M", "male employees": "M"}


def distinct_values(cur, table, col):
    cur.execute(f'SELECT DISTINCT "{col}" FROM {table} WHERE "{col}" IS NOT NULL ORDER BY 1')
    vals = [r[0] for r in cur.fetchall()]
    return [int(v) if isinstance(v, int) else str(v) for v in vals]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="dataset name, e.g. kaggle_hr")
    ap.add_argument("--table", required=True)
    ap.add_argument("--id-field", default="entity_id", help="column that identifies a person")
    ap.add_argument("--filters", nargs="+", required=True, help="columns a question can filter on")
    ap.add_argument("--targets", nargs="+", required=True, help="attr=agg1,agg2 ... e.g. salary=avg,max,min")
    ap.add_argument("--homogeneity", required=True, help="column checked by l-diversity (R4)")
    ap.add_argument("--mode", default="structured", choices=["structured", "documents"])
    ap.add_argument("--rules", help="documents mode: JSON with unit, per_person, order_field and values rules "
                                    "(optional keys: aliases, meanings)")
    ap.add_argument("--surname-aliases", nargs="*", default=[],
                    help="filter columns whose values look like 'skilling-j': add the surname as an alias")
    ap.add_argument("--description", default="")
    a = ap.parse_args()

    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    filters = {c: {"values": distinct_values(cur, a.table, c)} for c in a.filters}
    cur.close()
    conn.close()

    targets = {}
    for t in a.targets:
        attr, aggs = t.split("=", 1)
        targets[attr] = {"aggregates": aggs.split(",")}

    aliases = {}
    for col, spec in filters.items():
        if set(spec["values"]) == {"F", "M"}:
            aliases[col] = GENDER_ALIASES

    cfg = {
        "dataset": a.name,
        "description": a.description,
        "table": a.table,
        "filters": filters,
        "lookup_key": None,
        "targets": targets,
        "aliases": aliases,
        "storage": {
            "mode": a.mode,
            "table": a.table,
            "id_field": a.id_field,
            "homogeneity_attr": a.homogeneity,
            "text_field": "content",
            "embedding_field": "embedding",
            "embed_model": "all-minilm",
            "top_k": 20,
        },
    }
    for col in a.surname_aliases:
        surnames = {}
        for v in filters[col]["values"]:
            surnames.setdefault(str(v).split("-")[0], []).append(v)
        aliases.setdefault(col, {}).update({s: vs[0] for s, vs in surnames.items() if len(vs) == 1 and s != vs[0]})
    if a.rules:
        rules = json.load(open(a.rules))
        # wording hints for the parser: keep only aliases whose value exists in this data
        for col, m in rules.pop("aliases", {}).items():
            if col in filters:
                ok = {k: v for k, v in m.items() if v in filters[col]["values"]}
                aliases.setdefault(col, {}).update(ok)
        for t, words in rules.pop("keywords", {}).items():
            if t in targets:
                targets[t]["keywords"] = words
        for t, meaning in rules.pop("meanings", {}).items():
            if t in targets:
                targets[t]["meaning"] = meaning
        cfg["storage"].update(rules)
        missing = [t for t in targets if t not in cfg["storage"].get("values", {})]
        if missing and a.mode == "documents":
            raise SystemExit(f"--rules has no rule for target(s): {missing}")
    out = os.path.join(ROOT, "parser", "datasets", f"{a.name}.json")
    with open(out, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"wrote {os.path.relpath(out, ROOT)}")
    for col, spec in filters.items():
        print(f"  {col}: {len(spec['values'])} values")


if __name__ == "__main__":
    main()
