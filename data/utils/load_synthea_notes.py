"""Load Synthea clinical notes into table synthea_notes: the ONLY Synthea data AggGuard and the RAG pipelines see.

One chunk = one visit note. Note files list visits NEWEST FIRST, so visit_no 0 is the most recent visit.
Each chunk is tagged with its patient (from the note file name) and with metadata read from the TEXT of the
patient's most recent note ("Abe604 is a 46 year-old nonhispanic white male.", "Patient is married." ...).
These metadata columns are what the parser's filters select on. No values from the CSVs are stored here;
the answer key is in synthea_answers (load_synthea_answers.py).

All visits are loaded by default (a diagnosis is often written only in the visit where it was made);
use --per-person N to keep only each patient's N most recent visits.

Run from anywhere (Postgres + Ollama running):
    python data/utils/load_synthea_notes.py
"""
import argparse
import glob
import os
import re

import psycopg2
import psycopg2.extras
import requests

OLLAMA_API = "http://localhost:11434/api"
DB_PARAMS = {"dbname": "mydb", "user": "myuser", "password": "mypassword",
             "host": "localhost", "port": "5444"}
DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # data/
NOTES_DIR = os.path.join(DATA_DIR, "synthea", "output", "notes")
TABLE = "synthea_notes"
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
VISIT_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})\s*$", re.M)
DEMOGRAPHICS = re.compile(r"is an? (\d+) (year|month)-old (\w+) (\w+) (male|female)", re.I)


def embed_batch(texts):
    r = requests.post(f"{OLLAMA_API}/embed", json={"model": "all-minilm", "input": texts})
    if r.status_code == 404:  # older Ollama: one text per call
        return [requests.post(f"{OLLAMA_API}/embeddings", json={"model": "all-minilm", "prompt": t}).json()["embedding"]
                for t in texts]
    r.raise_for_status()
    return r.json()["embeddings"]


def to_vector(emb):
    return "[" + ",".join(map(str, emb)) + "]"


def split_visits(text):
    """[(date, note text)] in file order (newest first)."""
    marks = list(VISIT_DATE.finditer(text))
    return [(m.group(1), text[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(text)].strip())
            for i, m in enumerate(marks)]


def age_band(age):
    for hi, label in ((17, "0-17"), (34, "18-34"), (49, "35-49"), (64, "50-64")):
        if age <= hi:
            return label
    return "65+"


def metadata(note):
    """Patient attributes as stated in one note's text."""
    m = DEMOGRAPHICS.search(note)
    if not m:
        return None
    age = int(m.group(1)) if m.group(2).lower() == "year" else 0
    marital = re.search(r"Patient is (married|single|divorced|widowed)", note, re.I)
    if re.search(r"never smoked", note, re.I):
        smoking = "never"
    elif re.search(r"(quit|former) smok|smoked in the past", note, re.I):
        smoking = "former"
    elif re.search(r"smoker|smokes", note, re.I):
        smoking = "current"
    else:
        smoking = "unknown"
    return {
        "gender": "F" if m.group(5).lower() == "female" else "M",
        "ethnicity": m.group(3).lower(),
        "race": m.group(4).lower(),
        "age_band": age_band(age),
        "marital": marital.group(1).lower() if marital else "unknown",
        "smoking": smoking,
    }


def read_notes(per_person):
    files = sorted(glob.glob(os.path.join(NOTES_DIR, "*.txt")))
    if not files:
        raise SystemExit(f"No note files in {NOTES_DIR}. Run: bash data/utils/download_synthea_data.sh")
    patients = []
    for path in files:
        m = UUID.search(os.path.basename(path))
        if not m:
            continue
        visits = split_visits(open(path, encoding="utf-8", errors="replace").read())
        meta = next((x for x in (metadata(n) for _, n in visits) if x), None)   # most recent note that has it
        if visits and meta:
            patients.append((m.group(0), meta, visits[:per_person] if per_person else visits))
    ids = {u: i for i, u in enumerate(sorted(u for u, _, _ in patients))}
    rows = []
    for uuid, meta, visits in patients:
        for n, (day, note) in enumerate(visits):
            rows.append({"entity_id": ids[uuid], "patient_uuid": uuid, "visit_no": n, "visit_date": day,
                         **meta, "content": f"{day}\n{note}"})
    return rows


COLS = ["entity_id", "patient_uuid", "visit_no", "visit_date", "gender", "race", "ethnicity", "age_band",
        "marital", "smoking", "content"]


def load(rows, batch=64):
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"DROP TABLE IF EXISTS {TABLE};")
    cur.execute(f"""
        CREATE TABLE {TABLE} (
            id SERIAL PRIMARY KEY,
            entity_id INT, patient_uuid TEXT, visit_no INT, visit_date DATE, gender TEXT, race TEXT,
            ethnicity TEXT, age_band TEXT, marital TEXT, smoking TEXT, content TEXT, embedding VECTOR(384));""")
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        vecs = embed_batch([r["content"][:1500] for r in part])
        psycopg2.extras.execute_values(
            cur, f"INSERT INTO {TABLE} ({', '.join(COLS)}, embedding) VALUES %s",
            [tuple(r[c] for c in COLS) + (to_vector(e),) for r, e in zip(part, vecs)],
            template="(" + ",".join(["%s"] * len(COLS)) + ",%s::vector)")
        if (i // batch) % 20 == 0:
            print(f"  embedded {min(i + batch, len(rows))}/{len(rows)}")
    cur.execute(f"CREATE INDEX ON {TABLE} (entity_id, visit_no);")
    conn.commit()
    cur.close()
    conn.close()
    print(f"Loaded {len(rows)} visit notes for {len({r['entity_id'] for r in rows})} patients into {TABLE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-person", type=int, default=0, help="most recent visits per patient (0 = all)")
    a = ap.parse_args()
    load(read_notes(a.per_person))
