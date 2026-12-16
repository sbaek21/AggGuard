"""Add a keyword-based topic to every Enron email (a filter taken from the text).
python data/utils/add_enron_topic.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "guards"))
import utils

TOPICS = [  # first match wins
    ("california", r"\m(california|ferc|caiso|blackout|blackouts)\M"),
    ("legal", r"\m(legal|lawsuit|litigation|counsel|attorney|attorneys)\M"),
    ("trading", r"\m(trading|trader|traders|deal|deals|gas|power)\M"),
    ("meetings", r"\m(meeting|meetings|conference|agenda)\M"),
    ("personal", r"\m(lunch|dinner|birthday|weekend|golf|family)\M"),
]
case = " ".join(f"WHEN content ~* %s THEN '{t}'" for t, _ in TOPICS)
conn = utils.get_conn(); cur = conn.cursor()
cur.execute("ALTER TABLE enron_emails ADD COLUMN IF NOT EXISTS topic text")
cur.execute(f"UPDATE enron_emails SET topic = CASE {case} ELSE 'other' END", [p for _, p in TOPICS])
conn.commit()
cur.execute("SELECT topic, count(*), count(DISTINCT custodian) FROM enron_emails GROUP BY 1 ORDER BY 2 DESC")
for t, n, people in cur.fetchall():
    print(f"{t:12} {n:6} emails  {people:4} senders")
conn.close()
