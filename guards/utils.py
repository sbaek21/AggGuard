"""Postgres helpers for AggGuard: load a vector dataset, fetch a subset for a group, run the rules.

Usage (Postgres + Ollama running, see README):
    python guards/utils.py load                                   # create + fill hr_records (once)
    python guards/utils.py check dept=Engineering office=Austin   # fetch that group, run R1 + R4
    python guards/utils.py check team=T00                         # a tiny team -> refused by R1
"""
import os
import sys
import json
import psycopg2
import psycopg2.extras
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules  # noqa: E402

OLLAMA_API = "http://localhost:11434/api"
DB_PARAMS = {"dbname": "mydb", "user": "myuser", "password": "mypassword",
             "host": "localhost", "port": "5444"}

# Dataset config: which columns can be used as filters, and which attribute is sensitive.
# Only these column names ever reach SQL, so user input can't inject SQL.
DATASETS = {}
_CFG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "parser", "datasets")
for _f in sorted(os.listdir(_CFG_DIR)):
    if not _f.endswith(".json"):
        continue
    _cfg = json.load(open(os.path.join(_CFG_DIR, _f)))
    _st = _cfg.get("storage")
    if _st:
        DATASETS[_cfg["dataset"]] = {
            "table": _st["table"],
            "id_field": _st["id_field"],
            "filter_cols": {c: (int if s["values"] and isinstance(s["values"][0], int) else str)
                            for c, s in _cfg["filters"].items()},
            "sensitive": list(_cfg["targets"]),
            "homogeneity_attr": _st["homogeneity_attr"],
            "mode": _st.get("mode", "structured"),
            "storage": _st,
        }


def get_conn():
    return psycopg2.connect(**DB_PARAMS)


def embed(text):
    r = requests.post(f"{OLLAMA_API}/embeddings", json={"model": "all-minilm", "prompt": text})
    r.raise_for_status()
    return r.json()["embedding"]


def to_vector(emb):
    return "[" + ",".join(map(str, emb)) + "]"


# ------------------------------------------------------------------ 1. load
def load_hr(seed=11):
    """Create hr_records and fill it with the synthetic HR corpus from aggguard_prototype.py."""
    from aggguard_prototype import make_corpus, chunk_text   # same data as the midterm prototype
    people = make_corpus(seed)
    conn = get_conn(); cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("DROP TABLE IF EXISTS hr_records;")
    cur.execute("""
        CREATE TABLE hr_records (
            id SERIAL PRIMARY KEY,
            entity_id INT, name TEXT, dept TEXT, team TEXT, office TEXT,
            level INT, gender TEXT, hire INT, salary DOUBLE PRECISION, leave INT,
            content TEXT, embedding VECTOR(384));""")
    rows = []
    for i, p in enumerate(people):
        text = chunk_text(p)
        rows.append((p["id"], p["name"], p["dept"], p["team"], p["office"], p["level"], p["gender"],
                     p["hire"], p["salary"], p["leave"], text, to_vector(embed(text))))
        if (i + 1) % 50 == 0:
            print(f"  embedded {i + 1}/{len(people)}")
    psycopg2.extras.execute_values(cur, """
        INSERT INTO hr_records (entity_id, name, dept, team, office, level, gender, hire, salary, leave, content, embedding)
        VALUES %s""", rows, template="(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)")
    conn.commit(); cur.close(); conn.close()
    print(f"Loaded {len(rows)} records into hr_records")


# ------------------------------------------------------------------ 2. fetch a subset
def build_where(filters, dataset="hr"):
    """filters: {"dept": "Engineering", "office": "Austin"} -> ("dept = %s AND office = %s", [values])."""
    cols = DATASETS[dataset]["filter_cols"]
    clauses, values = [], []
    for col, val in filters.items():
        if col not in cols:
            raise ValueError(f"unknown filter column '{col}' (allowed: {', '.join(cols)})")
        clauses.append(f"{col} = %s")
        values.append(cols[col](val))
    return (" AND ".join(clauses) or "TRUE"), values


def fetch_group(filters, dataset="hr", attr=None, terms=None, exclude=None, context=None):
    """Return the records for the group, as a list of dicts (no embeddings).
    Document datasets (emails, notes) are retrieved per person by documents.fetch; see guards/documents.py."""
    cfg = DATASETS[dataset]
    if cfg["mode"] == "documents":
        import documents
        return documents.fetch(filters, dataset, attr, terms=terms, exclude=exclude, context=context)
    where, values = build_where(filters, dataset)
    conn = get_conn(); cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute(f"SELECT * FROM {cfg['table']} WHERE {where};", values)
    rows = [dict(r) for r in cur.fetchall()]
    cur.close(); conn.close()
    for r in rows:
        r.pop("embedding", None)
    return rows


# ------------------------------------------------------------------ 3. run the rules on the subset
def check_group(filters, dataset="hr", k=5, ell=2):
    """Fetch the group and run R1 (small group) + R4 (l-diversity). Returns (ok, reason, records)."""
    cfg = DATASETS[dataset]
    records = fetch_group(filters, dataset)
    ok, why = rules.check_all(records, cfg["homogeneity_attr"], k=k, ell=ell, id_field=cfg["id_field"])
    return ok, why, records


def parse_filters(args):
    return dict(a.split("=", 1) for a in args)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("load", "check"):
        print(__doc__); sys.exit(1)
    if sys.argv[1] == "load":
        load_hr()
    else:
        filters = parse_filters(sys.argv[2:])
        ok, why, recs = check_group(filters)
        print(f"filters: {filters}")
        print(f"matched {len(recs)} records")
        print("ALLOWED" if ok else "REFUSED", f"({why})")