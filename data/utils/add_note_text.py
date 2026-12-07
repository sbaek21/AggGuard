"""Add each patient's OLDER visits to synthea_notes as text only (no embeddings), in seconds.

load_synthea_notes.py --per-person N embedded only the N most recent visits. Diagnoses are often written only in
the visit where they were made, years back, so the remaining visits are added here with embedding = NULL.
The LLM parser's search terms find them by keyword; nothing is re-embedded and existing rows are untouched.
Running it again adds nothing new.

Run from anywhere (Postgres running):
    python data/utils/add_note_text.py
"""
import glob
import os
import sys

import psycopg2
import psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_synthea_notes import DB_PARAMS, NOTES_DIR, TABLE, UUID, split_visits  # noqa: E402

META = ["gender", "race", "ethnicity", "age_band", "marital", "smoking"]


def main():
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(f"SELECT DISTINCT ON (patient_uuid) patient_uuid, entity_id, {', '.join(META)} "
                f"FROM {TABLE} ORDER BY patient_uuid, visit_no;")
    known = {r[0]: r[1:] for r in cur.fetchall()}
    cur.execute(f"SELECT patient_uuid, max(visit_no) FROM {TABLE} GROUP BY patient_uuid;")
    loaded = dict(cur.fetchall())
    rows = []
    for path in sorted(glob.glob(os.path.join(NOTES_DIR, "*.txt"))):
        m = UUID.search(os.path.basename(path))
        if not m or m.group(0) not in known:
            continue
        uuid = m.group(0)
        entity_id, *meta = known[uuid]
        visits = split_visits(open(path, encoding="utf-8", errors="replace").read())
        for n, (day, note) in enumerate(visits):
            if n > loaded[uuid]:
                rows.append((entity_id, uuid, n, day, *meta, f"{day}\n{note}"))
    cols = ["entity_id", "patient_uuid", "visit_no", "visit_date", *META, "content"]
    psycopg2.extras.execute_values(cur, f"INSERT INTO {TABLE} ({', '.join(cols)}) VALUES %s", rows, page_size=1000)
    conn.commit()
    cur.execute(f"SELECT count(*), count(embedding) FROM {TABLE};")
    total, embedded = cur.fetchone()
    cur.close()
    conn.close()
    print(f"Added {len(rows)} older visits as text. {TABLE}: {total} visits, {embedded} with embeddings.")


if __name__ == "__main__":
    main()
