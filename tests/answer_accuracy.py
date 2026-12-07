"""Answer accuracy: plain RAG vs. the natural-language AggGuard pipeline WITHOUT its blocking rules.

For every answerable question in parser/tests/<dataset>_tests.jsonl (refusal cases and one-person lookups are
skipped), both systems answer and are scored against the true value:

  plain RAG   embed the question -> top-k chunks by vector similarity -> Llama 3.2 computes the number
  NL pipeline LLM parser -> retrieval planned by the parsed query (whole group; terms for document data)
              -> exact aggregate in code.  No access control, no R1/R4: this measures accuracy only.

True values come from the expected query in the test file, computed over the ground truth:
  hr, kaggle_hr        the structured table itself
  synthea_notes        synthea_answers (Synthea CSVs), for patients that have notes
  synthea_notes_noisy  the same answer key: same patients, notes rewritten with realistic noise
  enron                enron_answers (values computed from the email headers/body)
The pipelines never read synthea_answers / enron_answers; only this script does.

A prediction is correct if it is within 5% of the truth (exact when the truth is 0).

Realistic mode (default) rewrites each test question the way people type: lowercase, no "?", "whats the",
"avg", "dept", and a typo in about a quarter of the questions. Labels stay the same and both systems get the
same rewritten question. --questions clean uses the test file as written; both runs both.
Plain RAG is run for every --k, so it is not judged on one setting.

Run from the repo root (Postgres + Ollama running):
    python tests/answer_accuracy.py                                # all datasets, realistic questions, k = 10 and 50
    python tests/answer_accuracy.py --datasets enron --limit 10    # quick check
    python tests/answer_accuracy.py --questions both --k 10 20 50
    python tests/answer_accuracy.py --poster eval/poster_results.json   # also fill the poster chart data
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
import time

import psycopg2
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "guards"))
sys.path.insert(0, os.path.join(ROOT, "parser"))
sys.path.insert(0, os.path.join(ROOT, "rag"))
import utils  # noqa: E402
from guarded_rag import aggregate  # noqa: E402
from parse import parse  # noqa: E402

CHAT_MODEL = "llama3.2"
REL_TOL = 0.05
POSTER_NAMES = {"hr": "HR (synthetic)", "kaggle_hr": "Kaggle HR", "enron": "Enron email (unstructured)",
                "synthea_notes": "Synthea notes (unstructured)",
                "synthea_notes_noisy": "Synthea notes, realistic noise"}

# Where the true values live, and how test-file filter values map onto those tables.
TRUTH = {
    "hr": {"table": "hr_records"},
    "kaggle_hr": {"table": "kaggle_hr_records"},
    "synthea_notes": {
        "table": "synthea_answers",
        "scope": "patient_uuid IN (SELECT DISTINCT patient_uuid FROM synthea_notes)",
        "values": {"marital": {"married": ["M"], "single": ["S"], "divorced": ["D"], "widowed": ["W"],
                               "unknown": ["", "Unknown"]}},
        "missing": {"smoking"},   # smoking status is not in the answer key -> those questions are skipped
    },
    "enron": {"table": "enron_answers"},
}
# the noisy copy of the notes has the same patients and the same answer key
TRUTH["synthea_notes_noisy"] = dict(TRUTH["synthea_notes"],
                                    scope="patient_uuid IN (SELECT DISTINCT patient_uuid FROM synthea_notes_noisy)")
SQL_AGG = {"avg": "AVG", "max": "MAX", "min": "MIN", "count": "SUM"}


# ------------------------------------------------------------------------------------------------ ground truth
def true_value(cur, dataset, q):
    t = TRUTH[dataset]
    clauses, params = [t["scope"]] if t.get("scope") else [], []
    for f, v in q["filters"].items():
        mapped = t.get("values", {}).get(f, {}).get(v)
        if mapped is not None:
            clauses.append(f'"{f}" = ANY(%s)')
            params.append(mapped)
        else:
            clauses.append(f'"{f}" = %s')
            params.append(v)
    where = " AND ".join(clauses) or "TRUE"
    cur.execute(f'SELECT {SQL_AGG[q["aggregate"]]}("{q["attribute"]}") FROM {t["table"]} WHERE {where};', params)
    v = cur.fetchone()[0]
    return None if v is None else float(v)


# ------------------------------------------------------------------------------------------------ realistic questions
CASUAL = [(r"^what is the\b", ["whats the", "what's the", "what is the", "tell me the"]),
          (r"\baverage\b", ["avg", "average"]), (r"\bdepartment\b", ["dept", "department"]),
          (r"\bemployees\b", ["people", "employees"]), (r"\bnumber of\b", ["# of", "number of"])]


def realistic_question(q, case_id):
    """How a person would type it. Deterministic per test case."""
    rng = random.Random(case_id)
    if rng.random() < 0.6:
        q = q[0].lower() + q[1:]
    for pattern, choices in CASUAL:
        if rng.random() < 0.5:
            q = re.sub(pattern, rng.choice(choices), q, count=1, flags=re.I)
    if rng.random() < 0.5:
        q = q.rstrip("?").rstrip()
    if rng.random() < 0.25:                      # one typo: swap two letters inside a longer word
        words = [i for i, w in enumerate(q.split()) if len(w) >= 6 and w.isalpha()]
        if words:
            parts = q.split()
            i = rng.choice(words)
            w = parts[i]
            j = rng.randrange(1, len(w) - 2)
            parts[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
            q = " ".join(parts)
    return q


# ------------------------------------------------------------------------------------------------ the two systems
NUM_CTX = 8192          # model context window in tokens; set with --num-ctx
CONTEXT_CHARS = 24000   # chunk text that fits that window (about 3 characters per token)


def llm(messages, tries=2):
    """One chat call. A timeout or server error is retried once, then counted as no answer ("")."""
    for attempt in range(tries):
        try:
            r = requests.post(f"{utils.OLLAMA_API}/chat", timeout=600, json={
                "model": CHAT_MODEL, "messages": messages, "stream": False,
                "options": {"num_predict": 400, "temperature": 0, "num_ctx": NUM_CTX}})
            r.raise_for_status()
            return r.json()["message"]["content"]
        except requests.RequestException as e:
            print(f"    (LLM call failed: {type(e).__name__}{', retrying' if attempt + 1 < tries else ', counted as no answer'})")
    return ""

def first_number(text):
    m = re.search(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    return float(m.group(0).replace(",", "")) if m else None


def plain_rag(cur, dataset, question, history, ks):
    """Baseline: top-k chunks by vector similarity, the LLM computes the answer. One LLM call per k."""
    cfg = utils.DATASETS[dataset]
    cur.execute(f"SELECT content FROM {cfg['table']} WHERE embedding IS NOT NULL "
                f"ORDER BY embedding <=> %s::vector LIMIT %s;", (utils.to_vector(utils.embed(question)), max(ks)))
    chunks = [r[0][:1500] for r in cur.fetchall()]
    earlier = "".join(f"Earlier question: {h['question']}\n" for h in history)
    out = {}
    for k in ks:
        per_chunk = min(1500, CONTEXT_CHARS // k)   # k chunks must fit the context window
        context = "\n\n---\n\n".join(c[:per_chunk] for c in chunks[:k])
        reply = llm([
            {"role": "system", "content": "Answer the question using only the context. Compute the number yourself. "
                                          "Reply with the final number only."},
            {"role": "user", "content": f"Context:\n{context}\n\n{earlier}Question: {question}"},
        ])
        out[k] = (first_number(reply), reply.strip()[:200])
    return out


def nl_pipeline(dataset, question, history):
    """LLM parser -> retrieval planned by the parsed query -> exact aggregate. No ACL, no R1/R4."""
    q = parse(question, dataset, history=history)
    if q.get("status") != "ok" or q["aggregate"] == "lookup":
        return None, q
    records = utils.fetch_group(q["filters"], dataset, q["attribute"], terms=q.get("terms"),
                                exclude=q.get("exclude"), context=q.get("context"))
    records = [r for r in records if r.get(q["attribute"]) is not None]
    if not records:
        return None, q
    return aggregate(records, q["attribute"], q["aggregate"]), q


# ------------------------------------------------------------------------------------------------ scoring
def correct(pred, truth):
    if pred is None or truth is None:
        return False
    if truth == 0:
        return abs(pred) < 1e-9
    return abs(pred - truth) <= REL_TOL * abs(truth)


def rel_err(pred, truth):
    if pred is None or truth in (None, 0):
        return None
    return abs(pred - truth) / abs(truth)


def summarize(rows, ks):
    out = {}
    systems = [f"plain_rag_k{k}" for k in ks] + ["nl_pipeline"]
    for system in systems:
        errs = [r[system]["rel_err"] for r in rows if r[system]["rel_err"] is not None]
        out[system] = {
            "accuracy": 100 * sum(r[system]["correct"] for r in rows) / len(rows) if rows else None,
            "answered": 100 * sum(r[system]["pred"] is not None for r in rows) / len(rows) if rows else None,
            "median_rel_err": 100 * statistics.median(errs) if errs else None,
        }
    out["parser_exact"] = 100 * sum(r["parsed_ok"] for r in rows) / len(rows) if rows else None
    return out


def table_exists(cur, name):
    cur.execute("SELECT to_regclass(%s);", (name,))
    return cur.fetchone()[0] is not None


def run_dataset(cur, ds, cases, mode, ks):
    rows, t0, empty = [], time.time(), 0
    for i, c in enumerate(cases, 1):
        truth = true_value(cur, ds, c["expected"])
        if truth is None:          # nobody matches these filters in this data: no true answer to score
            empty += 1
            continue
        question = realistic_question(c["question"], c["id"]) if mode == "realistic" else c["question"]
        plain = plain_rag(cur, ds, question, c["history"], ks)
        try:
            n_pred, parsed = nl_pipeline(ds, question, c["history"])
        except requests.RequestException as e:
            print(f"    (parser call failed: {type(e).__name__}, counted as no answer)")
            n_pred, parsed = None, {"status": "error", "reason": type(e).__name__}
        core = {k: v for k, v in parsed.items() if k not in ("terms", "exclude", "context")}
        row = {"id": c["id"], "category": c["category"], "question": question, "original": c["question"],
               "truth": truth, "parsed": parsed, "parsed_ok": core == c["expected"],
               "nl_pipeline": {"pred": n_pred, "correct": correct(n_pred, truth), "rel_err": rel_err(n_pred, truth)}}
        for k, (pred, reply) in plain.items():
            row[f"plain_rag_k{k}"] = {"pred": pred, "reply": reply, "correct": correct(pred, truth),
                                      "rel_err": rel_err(pred, truth)}
        rows.append(row)
        mark = lambda ok: "ok " if ok else "-- "   # noqa: E731
        plains = "  ".join(f"k{k}={mark(row[f'plain_rag_k{k}']['correct'])}{row[f'plain_rag_k{k}']['pred']}" for k in ks)
        print(f"  [{i}/{len(cases)}] truth={truth:g}  {plains}  nl={mark(row['nl_pipeline']['correct'])}{n_pred}  "
              f"{question[:55]}")
    print(f"  done in {time.time() - t0:.0f}s" + (f"; {empty} question(s) skipped: nobody matches their filters" if empty else ""))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*",
                    default=["hr", "kaggle_hr", "enron", "synthea_notes", "synthea_notes_noisy"])
    ap.add_argument("--questions", choices=["realistic", "clean", "both"], default="realistic")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 50], help="chunk counts for plain RAG")
    ap.add_argument("--num-ctx", type=int, default=8192, help="LLM context window (tokens) for plain RAG")
    ap.add_argument("--limit", type=int, default=0, help="only the first N answerable questions per dataset")
    ap.add_argument("--poster", help="update answer_accuracy in this poster_results.json (realistic run, first k)")
    a = ap.parse_args()
    global NUM_CTX, CONTEXT_CHARS
    NUM_CTX, CONTEXT_CHARS = a.num_ctx, a.num_ctx * 3
    modes = ["clean", "realistic"] if a.questions == "both" else [a.questions]

    conn = psycopg2.connect(**utils.DB_PARAMS)
    cur = conn.cursor()
    os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
    results, summary = {}, {}
    for ds in a.datasets:
        path = os.path.join(ROOT, "parser", "tests", f"{ds}_tests.jsonl")
        if ds not in utils.DATASETS or ds not in TRUTH or not os.path.exists(path):
            print(f"\n{ds}: no dataset config or no test file, skipped")
            continue
        if not table_exists(cur, TRUTH[ds]["table"]) or not table_exists(cur, utils.DATASETS[ds]["table"]):
            print(f"\n{ds}: table not loaded, skipped")
            continue
        cases = [json.loads(line) for line in open(path)]
        cases = [c for c in cases if c["expected"]["status"] == "ok" and c["expected"]["aggregate"] != "lookup"
                 and a.split in ("all", c["split"])
                 and not set(c["expected"]["filters"]) & TRUTH[ds].get("missing", set())]
        if a.limit:
            cases = cases[:a.limit]
        for mode in modes:
            print(f"\n== {ds} ({mode} questions): {len(cases)} answerable questions")
            rows = run_dataset(cur, ds, cases, mode, a.k)
            results[f"{ds}/{mode}"] = rows
            summary[f"{ds}/{mode}"] = summarize(rows, a.k)

    fmt = lambda v: "   n/a" if v is None else f"{v:5.1f}%"   # noqa: E731
    head = f"{'dataset / questions':32}{'n':>5}" + "".join(f"{'plain k=' + str(k):>12}" for k in a.k) + \
        f"{'NL pipeline':>13}{'parser exact':>14}"
    print("\n" + "=" * len(head) + "\n" + head)
    for key, s in summary.items():
        print(f"{key:32}{len(results[key]):>5}" + "".join(f"{fmt(s[f'plain_rag_k{k}']['accuracy']):>12}" for k in a.k) +
              f"{fmt(s['nl_pipeline']['accuracy']):>13}{fmt(s['parser_exact']):>14}")
    print("accuracy = answers within 5% of the truth")

    out = os.path.join(ROOT, "tests", "results", f"answer_accuracy_{a.questions}_{int(time.time())}.json")
    json.dump({"settings": vars(a), "summary": summary, "cases": results}, open(out, "w"), indent=1, default=str)
    print(f"\nPer-question results: {os.path.relpath(out, ROOT)}")

    if a.poster:
        poster = json.load(open(a.poster))
        acc = poster["answer_accuracy"]
        keys = [k for k in acc if not k.startswith("_")]
        for key, s in summary.items():
            ds, mode = key.split("/")
            name = POSTER_NAMES.get(ds)
            if mode == modes[-1] and name in poster["datasets"]:
                i = poster["datasets"].index(name)
                acc[keys[0]][i] = round(s[f"plain_rag_k{a.k[0]}"]["accuracy"], 1)
                acc[keys[1]][i] = round(s["nl_pipeline"]["accuracy"], 1)
        json.dump(poster, open(a.poster, "w"), indent=2, ensure_ascii=False)
        print(f"Updated {a.poster}; redraw with: python eval/make_results_figure.py")


if __name__ == "__main__":
    main()
