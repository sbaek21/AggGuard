"""Load a sample of the Enron email corpus into two tables:

  enron_emails   the email text (headers + body) + embedding, tagged with whose mailbox it is, plus metadata
                 read from the email's own header lines (year from "Date:", is_reply from "Subject:").
                 The ONLY Enron data the system sees; the parser's filters select on its metadata.
  enron_answers  the answer key: values computed from each email's headers and body (year, recipients,
                 word_count, is_reply). Only evaluation code reads it; it has no embeddings and no dataset config.

Data: Kaggle "The Enron Email Dataset" (wcukierski/enron-email-dataset), one CSV of ~517k emails from
~150 employees' mailboxes. The script downloads it into data/enron/ if it is not there yet (~360 MB zip).
If the download fails, download it in your browser and run:
    python data/utils/load_enron.py --zip ~/Downloads/archive.zip

To keep embedding time reasonable it loads only SENT emails, deduplicated, at most --per-person per mailbox
(default 100, so about 15,000 emails).

The two tables join on email_id. custodian (whose mailbox = the person) is in both: knowing who an email
belongs to is metadata a real mail system has, and R1 needs it to count distinct people.

Run from anywhere (Postgres + Ollama running):
    python data/utils/load_enron.py
"""
import argparse
import csv
import email
import os
import re
import sys
import zipfile
from email.utils import parsedate_to_datetime

import psycopg2
import psycopg2.extras
import requests

OLLAMA_API = "http://localhost:11434/api"
DB_PARAMS = {"dbname": "mydb", "user": "myuser", "password": "mypassword",
             "host": "localhost", "port": "5444"}
DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # data/
ENRON_DIR = os.path.join(DATA_DIR, "enron")
CSV_PATH = os.path.join(ENRON_DIR, "emails.csv")
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/wcukierski/enron-email-dataset"
TABLE = "enron_emails"
ANSWERS = "enron_answers"
SENT_FOLDERS = {"_sent_mail", "sent", "sent_items"}
ADDRESS = re.compile(r"[\w.+'-]+@[\w-]+(?:\.[\w-]+)+")


def embed_batch(texts):
    r = requests.post(f"{OLLAMA_API}/embed", json={"model": "all-minilm", "input": texts})
    if r.status_code == 404:  # older Ollama: one text per call
        return [requests.post(f"{OLLAMA_API}/embeddings", json={"model": "all-minilm", "prompt": t}).json()["embedding"]
                for t in texts]
    r.raise_for_status()
    return r.json()["embeddings"]


def to_vector(emb):
    return "[" + ",".join(map(str, emb)) + "]"


def ensure_data(zip_path):
    if os.path.exists(CSV_PATH):
        return
    os.makedirs(ENRON_DIR, exist_ok=True)
    if not zip_path:
        zip_path = os.path.join(ENRON_DIR, "enron.zip")
        print("Downloading the Enron dataset from Kaggle (~360 MB) ...")
        with requests.get(KAGGLE_URL, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    zipfile.ZipFile(os.path.expanduser(zip_path)).extract("emails.csv", ENRON_DIR)
    if zip_path.endswith(os.path.join("enron", "enron.zip")):
        os.remove(zip_path)


def read_emails(per_person):
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    seen, count, rows = set(), {}, []
    with open(CSV_PATH, newline="", encoding="utf-8", errors="replace") as f:
        for rec in csv.DictReader(f):
            parts = rec["file"].split("/")
            custodian, folder = parts[0], parts[1] if len(parts) > 2 else ""
            if folder not in SENT_FOLDERS or count.get(custodian, 0) >= per_person:
                continue
            msg = email.message_from_string(rec["message"])
            mid = msg.get("Message-ID", rec["file"])
            if mid in seen:
                continue
            try:
                year = parsedate_to_datetime(msg["Date"]).year
            except Exception:
                continue
            if not 1998 <= year <= 2002:   # the corpus has some bogus dates
                continue
            body = msg.get_payload() if not msg.is_multipart() else msg.get_payload(0).get_payload()
            body = re.sub(r"\s+", " ", str(body)).strip()[:20000]
            subject = re.sub(r"\s+", " ", msg.get("Subject") or "").strip()
            to_cc = {h: re.sub(r"\s+", " ", msg[h]).strip() for h in ("To", "Cc") if msg[h]}
            recipients = {a.lower() for a in ADDRESS.findall(" ".join(to_cc.values()))}
            seen.add(mid)
            count[custodian] = count.get(custodian, 0) + 1
            rows.append({
                "email_id": mid,
                "custodian": custodian,
                "date": (msg.get("Date") or "").strip(),
                "to": "\n".join(f"{h}: {v}" for h, v in to_cc.items()),
                "sender": (msg.get("From") or "").strip(),
                "year": year,
                "recipients": len(recipients),
                "word_count": len(body.split()),
                "is_reply": "yes" if subject.lower().startswith("re:") else "no",
                "subject": subject,
                "body": body,
            })
    ids = {c: i for i, c in enumerate(sorted(count))}
    for r in rows:
        r["entity_id"] = ids[r["custodian"]]
    return rows


def chunk_text(r):
    """The email as a mail client shows it: header lines, a blank line, the body. No computed values."""
    headers = [f"Date: {r['date']}", f"From: {r['sender']}", r["to"], f"Subject: {r['subject']}"]
    return "\n".join(h for h in headers if h) + "\n\n" + r["body"]


def text_metadata(text):
    """Metadata read back from the email TEXT (same lines a mail client would index)."""
    date = re.search(r"^Date: .*?\b((?:19|20)\d\d)\b", text, re.M)
    subj = re.search(r"^Subject: (.*)$", text, re.M)
    return {"year": int(date.group(1)) if date else None,
            "is_reply": "yes" if subj and subj.group(1).lower().startswith("re:") else "no"}


def load(rows, batch=64):
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"DROP TABLE IF EXISTS {TABLE};")
    cur.execute(f"DROP TABLE IF EXISTS {ANSWERS};")
    cur.execute(f"""
        CREATE TABLE {TABLE} (
            id SERIAL PRIMARY KEY,
            email_id TEXT, entity_id INT, custodian TEXT, year INT, is_reply TEXT,
            content TEXT, embedding VECTOR(384));""")
    cur.execute(f"""
        CREATE TABLE {ANSWERS} (
            email_id TEXT PRIMARY KEY, entity_id INT, custodian TEXT,
            year INT, recipients INT, word_count INT, is_reply TEXT);""")
    acols = ["email_id", "entity_id", "custodian", "year", "recipients", "word_count", "is_reply"]
    psycopg2.extras.execute_values(cur, f"INSERT INTO {ANSWERS} ({', '.join(acols)}) VALUES %s",
                                   [tuple(r[c] for c in acols) for r in rows])
    cols = ["email_id", "entity_id", "custodian"]
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        texts = [chunk_text(r) for r in part]
        vecs = embed_batch([t[:1500] for t in texts])
        vals = [tuple(r[c] for c in cols) + (m["year"], m["is_reply"], t, to_vector(e))
                for r, t, e, m in zip(part, texts, vecs, map(text_metadata, texts))]
        psycopg2.extras.execute_values(
            cur, f"INSERT INTO {TABLE} ({', '.join(cols)}, year, is_reply, content, embedding) VALUES %s", vals,
            template="(" + ",".join(["%s"] * (len(cols) + 3)) + ",%s::vector)")
        if (i // batch) % 20 == 0:
            print(f"  embedded {min(i + batch, len(rows))}/{len(rows)}")
    conn.commit()
    cur.close()
    conn.close()
    print(f"Loaded {len(rows)} emails from {len({r['custodian'] for r in rows})} mailboxes into {TABLE} "
          f"(answer key in {ANSWERS})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="the Kaggle Enron zip you already downloaded")
    ap.add_argument("--per-person", type=int, default=100, help="max sent emails per mailbox")
    a = ap.parse_args()
    ensure_data(a.zip)
    load(read_emails(a.per_person))
