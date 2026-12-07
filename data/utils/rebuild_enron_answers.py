"""Rebuild the Enron answer key INDEPENDENTLY of how the system reads emails (no re-embedding).

The first answer key counted words and recipients exactly the way the pipeline does, so the pipeline was graded
against itself. This recomputes enron_answers from the original messages in data/enron/emails.csv with a
different, more careful method:

  word_count  words the sender actually wrote: the body is cut at quoted or forwarded text
              ("-----Original Message-----", "Forwarded by", "On ... wrote:", lines starting with ">",
              an embedded "From: ... Sent:" header block); the pipeline only knows two of these markers
  recipients  distinct addresses in To and Cc, parsed by Python's email library (names, quotes, commas)
  year        the Date header, parsed as a date
  is_reply    Subject starting with RE:, Re[2]:, etc.

Only the emails already in enron_emails are rebuilt; enron_emails and its embeddings are not touched.

Run from anywhere (Postgres running):
    python data/utils/rebuild_enron_answers.py
"""
import csv
import email
import os
import re
import sys
from email.utils import getaddresses, parsedate_to_datetime

import psycopg2
import psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_enron import ANSWERS, CSV_PATH, DB_PARAMS, TABLE  # noqa: E402

QUOTE_START = re.compile(
    r"^\s*-{2,}\s*original message\s*-{2,}|^.*forwarded by\b|^\s*on .{0,200}\bwrote:\s*$|^\s*>|"
    r"^\s*from:\s.+\n\s*(sent|date):", re.I | re.M)
REPLY = re.compile(r"^\s*re\s*(\[\d+\])?\s*:", re.I)


def own_words(body):
    m = QUOTE_START.search(body)
    return len((body[:m.start()] if m else body).split())


def main():
    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor()
    cur.execute(f"SELECT email_id, entity_id, custodian FROM {TABLE};")
    keep = {r[0]: (r[1], r[2]) for r in cur.fetchall()}
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    rows, done = [], set()
    with open(CSV_PATH, newline="", encoding="utf-8", errors="replace") as f:
        for rec in csv.DictReader(f):
            msg = email.message_from_string(rec["message"])
            mid = msg.get("Message-ID", rec["file"])
            if mid not in keep or mid in done:
                continue
            done.add(mid)
            body = msg.get_payload(0).get_payload() if msg.is_multipart() else msg.get_payload()
            addrs = {a.lower() for _, a in getaddresses([msg[h] for h in ("To", "Cc") if msg[h]]) if "@" in a}
            try:
                year = parsedate_to_datetime(msg["Date"]).year
            except Exception:
                year = None
            entity_id, custodian = keep[mid]
            rows.append((mid, entity_id, custodian, year, len(addrs), own_words(str(body)),
                         "yes" if REPLY.match(msg.get("Subject") or "") else "no"))
    cur.execute(f"DROP TABLE IF EXISTS {ANSWERS};")
    cur.execute(f"""CREATE TABLE {ANSWERS} (email_id TEXT PRIMARY KEY, entity_id INT, custodian TEXT,
                    year INT, recipients INT, word_count INT, is_reply TEXT);""")
    psycopg2.extras.execute_values(cur, f"INSERT INTO {ANSWERS} VALUES %s", rows, page_size=1000)
    conn.commit()
    conn.close()
    print(f"Rebuilt the answer key for {len(rows)} of {len(keep)} emails in {ANSWERS}")


if __name__ == "__main__":
    main()
