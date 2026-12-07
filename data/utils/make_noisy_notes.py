"""Make a REALISTIC copy of the Synthea notes: synthea_notes_noisy.

Synthea writes notes from a template, so every diagnosis is spelled the same way and keyword search is perfect.
Real clinical notes are messier. This copies synthea_notes and, with a fixed random seed, rewrites them:

  abbreviations   "diabetes mellitus type 2" -> T2DM / DM2 / NIDDM ...   "hypertension" -> HTN / high BP
  misspellings    diabetis, hypertention
  negations       "Patient denies diabetes." "No history of hypertension."   (patients who do NOT have it)
  family history  "Mother has type 2 diabetes."                           (anyone)
  uncertainty     "Rule out diabetes; A1c ordered."                       (patients who do NOT have it)

Who has which condition does not change: the answer key (synthea_answers) is the same, so accuracy on the noisy
copy is directly comparable. The answer key is read here only to decide where negations and "rule out" notes are
realistic; that is data generation, not the system under test.

It also writes parser/datasets/synthea_notes_noisy.json, a copy of the test questions, and reuses the
synthea_notes few-shot examples, so every tool treats it as a fifth dataset. Only changed visits that already
had an embedding are re-embedded.

Run from the repo root (Postgres + Ollama running, after load_synthea_notes.py and load_synthea_answers.py):
    python data/utils/make_noisy_notes.py
    python data/utils/make_noisy_notes.py --abbrev 0.6 --negation 0.3     # noisier
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter

import psycopg2
import psycopg2.extras

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from load_synthea_notes import DB_PARAMS, embed_batch, to_vector  # noqa: E402

SRC, DST = "synthea_notes", "synthea_notes_noisy"
CONDITIONS = {
    "diabetes": {
        "mention": re.compile(r"diabetes mellitus type 2|type (?:2|ii) diabetes mellitus|diabetes mellitus", re.I),
        "abbrev": ["T2DM", "DM2", "type 2 DM", "NIDDM", "DM type II"],
        "word": ("diabetes", "diabetis"),
        "negation": ["Patient denies diabetes.", "No history of diabetes.", "Negative for diabetes mellitus."],
        "family": ["Mother has type 2 diabetes.", "Family history of diabetes mellitus (father).",
                   "Sister diagnosed with diabetes."],
        "uncertain": ["Rule out diabetes; A1c ordered.", "Possible diabetes, to be confirmed at follow-up."],
    },
    "hypertension": {
        "mention": re.compile(r"essential hypertension|hypertension", re.I),
        "abbrev": ["HTN", "high BP", "elevated blood pressure (HTN)"],
        "word": ("hypertension", "hypertention"),
        "negation": ["Patient denies hypertension.", "No history of high blood pressure.", "Negative for HTN."],
        "family": ["Father has hypertension.", "Family history of high blood pressure (mother)."],
        "uncertain": ["Borderline blood pressure, rule out hypertension.", "Possible HTN, recheck BP next visit."],
    },
}


def noisy(text, truth, rng, a, stats):
    for cond, spec in CONDITIONS.items():
        def swap(m):
            if rng.random() < a.abbrev:
                stats[f"{cond}: abbreviated"] += 1
                return rng.choice(spec["abbrev"])
            return m.group(0)
        text = spec["mention"].sub(swap, text)
        right, wrong = spec["word"]
        if right in text.lower() and rng.random() < a.misspell:
            text = re.sub(right, wrong, text, count=1, flags=re.I)
            stats[f"{cond}: misspelled"] += 1
        extra = []
        if not truth.get(cond) and rng.random() < a.negation:
            extra.append(rng.choice(spec["negation"])); stats[f"{cond}: negation added"] += 1
        if rng.random() < a.family:
            extra.append(rng.choice(spec["family"])); stats[f"{cond}: family history added"] += 1
        if not truth.get(cond) and rng.random() < a.uncertain:
            extra.append(rng.choice(spec["uncertain"])); stats[f"{cond}: uncertain mention added"] += 1
        if extra:
            text = text.rstrip() + "\n\n# Additional Notes\n" + " ".join(extra)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abbrev", type=float, default=0.4, help="share of diagnosis mentions abbreviated")
    ap.add_argument("--misspell", type=float, default=0.1, help="share of visits with a misspelled condition")
    ap.add_argument("--negation", type=float, default=0.15, help="share of visits with a negated mention")
    ap.add_argument("--family", type=float, default=0.1, help="share of visits with a family-history mention")
    ap.add_argument("--uncertain", type=float, default=0.05, help="share of visits with a rule-out mention")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng, stats = random.Random(a.seed), Counter()

    conn = psycopg2.connect(**DB_PARAMS)
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT patient_uuid, diabetes, hypertension FROM synthea_answers;")
    truth = {r["patient_uuid"]: r for r in cur.fetchall()}
    cur.execute(f"SELECT * FROM {SRC} ORDER BY id;")
    rows = cur.fetchall()
    cols = [c for c in rows[0].keys() if c not in ("id", "embedding")]

    changed = []
    for r in rows:
        new = noisy(r["content"], truth.get(r["patient_uuid"], {}), rng, a, stats)
        if new != r["content"]:
            r["content"] = new
            if r["embedding"] is not None:
                changed.append(r)
    print(f"re-embedding {len(changed)} changed visits that had embeddings ...")
    for i in range(0, len(changed), 64):
        part = changed[i:i + 64]
        for r, e in zip(part, embed_batch([r["content"][:1500] for r in part])):
            r["embedding"] = to_vector(e)
        if (i // 64) % 20 == 0:
            print(f"  embedded {min(i + 64, len(changed))}/{len(changed)}")

    w = conn.cursor()
    w.execute(f"DROP TABLE IF EXISTS {DST};")
    w.execute(f"CREATE TABLE {DST} (LIKE {SRC} INCLUDING DEFAULTS);")
    psycopg2.extras.execute_values(
        w, f"INSERT INTO {DST} ({', '.join(cols)}, embedding) VALUES %s",
        [tuple(r[c] for c in cols) + (r["embedding"],) for r in rows],
        template="(" + ",".join(["%s"] * len(cols)) + ",%s::vector)", page_size=1000)
    w.execute(f"CREATE INDEX ON {DST} (entity_id, visit_no);")
    conn.commit()
    conn.close()
    print(f"Wrote {len(rows)} visits to {DST}. Changes:")
    for k, v in sorted(stats.items()):
        print(f"  {k:40} {v}")

    # dataset config, test questions and few-shot examples: same as synthea_notes
    cfg = json.load(open(os.path.join(ROOT, "parser", "datasets", f"{SRC}.json")))
    cfg["dataset"], cfg["table"], cfg["storage"]["table"] = DST, DST, DST
    cfg["description"] = "Synthea clinical notes with realistic noise (abbreviations, negations, family history)"
    json.dump(cfg, open(os.path.join(ROOT, "parser", "datasets", f"{DST}.json"), "w"), indent=2)
    with open(os.path.join(ROOT, "parser", "tests", f"{DST}_tests.jsonl"), "w") as f:
        for line in open(os.path.join(ROOT, "parser", "tests", f"{SRC}_tests.jsonl")):
            c = json.loads(line)
            c["dataset"], c["id"] = DST, c["id"].replace(SRC, DST)
            f.write(json.dumps(c) + "\n")
    ex = os.path.join(ROOT, "parser", "examples.py")
    s = open(ex).read()
    line = f'\nEXAMPLES["{DST}"] = EXAMPLES["{SRC}"]   # same questions, noisier notes\n'
    if line.strip() not in s:
        open(ex, "a").write(line)
    print(f"Wrote parser/datasets/{DST}.json and parser/tests/{DST}_tests.jsonl; examples shared with {SRC}.")


if __name__ == "__main__":
    main()
