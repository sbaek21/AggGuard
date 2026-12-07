"""Load Synthea clinical notes into table synthea_notes: the ONLY Synthea data AggGuard and the RAG pipelines see.

Each note file in data/synthea/output/notes/ belongs to one patient (the patient's id is in the file name),
so every chunk is tagged with patient_uuid and an entity_id (used by R1 to count distinct people).
No values from the CSVs are stored here; the answer key is in synthea_answers (load_synthea_answers.py).

To keep embedding time reasonable, only each patient's most recent --per-person chunks are loaded.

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


def embed_batch(texts):
    r = requests.post(f"{OLLAMA_API}/embed", json={"model": "all-minilm", "input": texts})
    if r.status_code == 404:  # older Ollama: one text per call
        return [requests.post(f"{OLLAMA_API}/embeddings", json={"model": "all-minilm", "prompt": t}).json()["embedding"]
                for t in texts]
    r.raise_for_status()
    return r.json()["embeddings"]


def to_vector(emb):
    return "[" + ",".join(map(str, emb)) + "]"


def chunks(text, size=1000):
    """Split on blank lines, then pack paragraphs into chunks of about `size` characters."""
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        if cur and len(cur) + len(para) > size:
            out.append(cur)
            cur = ""
        cur = (cur + "\n" + para).strip() if cur else para[:size * 2]
    if cur:
        out.append(cur)
    return out


def read_notes(per_person):
    files = sorted(glob.glob(os.path.join(NOTES_DIR, "*.txt")))
    if not files:
        raise SystemExit(f"No note files in {NOTES_DIR}. Run: bash data/utils/download_synthea_data.sh")
    rows, uuids = [], []
    for path in files:
        m = UUID.search(os.path.basename(path))
        if not m:
            print(f"  skipped (no patient id in file name): {os.path.basename(path)}")
            continue
        uuids.append(m.group(0))
        parts = chunks(open(path, encoding="utf-8", errors="replace").read())
        for n, text in list(enumerate(parts))[-per_person:]:   # most recent notes are at the end
            rows.append({"patient_uuid": m.group(0), "chunk_no": n, "content": text})
    ids = {u: i for i, u in enumerate(sorted(set(uuids)))}
    for r in rows:
        r["entity_id"] = ids[r["patient_uuid"]]
    return rows


def load(rows, batch=64):
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"DROP TABLE IF EXISTS {TABLE};")
    cur.execute(f"""
        CREATE TABLE {TABLE} (
            id SERIAL PRIMARY KEY,
            entity_id INT, patient_uuid TEXT, chunk_no INT, content TEXT, embedding VECTOR(384));""")
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        vals = [(r["entity_id"], r["patient_uuid"], r["chunk_no"], r["content"], to_vector(e))
                for r, e in zip(part, embed_batch([r["content"] for r in part]))]
        psycopg2.extras.execute_values(
            cur, f"INSERT INTO {TABLE} (entity_id, patient_uuid, chunk_no, content, embedding) VALUES %s",
            vals, template="(%s,%s,%s,%s,%s::vector)")
        if (i // batch) % 20 == 0:
            print(f"  embedded {min(i + batch, len(rows))}/{len(rows)}")
    conn.commit()
    cur.close()
    conn.close()
    print(f"Loaded {len(rows)} note chunks for {len({r['entity_id'] for r in rows})} patients into {TABLE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-person", type=int, default=30, help="max note chunks per patient (most recent)")
    a = ap.parse_args()
    load(read_notes(a.per_person))
