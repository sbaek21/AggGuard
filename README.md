# AggGuard

**Deterministic disclosure control for multi-turn RAG assistants.**
CS562 (Fall 2026), Team 7: Sunwoo Baek, Parnavi Kulkarni, Muskan Shivnani.

## Introduction

RAG assistants often block access to individual records but still answer aggregate questions ("What is the average salary in Sales?"). Those answers can leak individuals: the average of a one-person group *is* that person's value, and two large averages that differ by one person reveal that person by subtraction.

AggGuard is an inference-time layer that sits inside a RAG pipeline:

1. **LLM parser** (Llama 3.2 3B via Ollama): turns a natural-language question, plus earlier turns, into a structured group query (aggregate, attribute, filters).
2. **Full-group retrieval**: fetches every record in that group, from a table or from free-text documents, instead of the top-k chunks.
3. **Deterministic rules**, checked against a per-session memory of answered groups:
   - **R1** small-group suppression (k = 5)
   - **R2** overlap audit
   - **R3** linear (reconstruction) audit
   - **R4** ℓ-diversity (ℓ = 2)
4. **Reply LLM**: phrases only the approved number, or the refusal. It never sees the records.

The aggregate is computed in code, so answers are exact when released. The repo also contains the baselines (plain top-k RAG, access control, differential privacy), five natural-language attack families, and the evaluation scripts.

## Repository layout

```
parser/        LLM parser (parse.py, llm.py), few-shot examples, per-dataset configs (datasets/*.json), parser tests
guards/        utils.py (DB + group retrieval), documents.py (free-text retrieval),
               rules.py (R1, R4), query_audit.py (R2, R3), acl.py, dp.py
rag/           guarded_rag.py: end-to-end pipeline (ask / answer), CLI
attacks/       attack generators (small_cell, direct_lookup, differencing, linear_combination, homogeneity) + run.py
tests/         answer_accuracy.py (plain RAG vs NL pipeline), test_query_audit.py; outputs go to tests/results/
eval/          table/figure scripts for the report and poster
data/utils/    download and load scripts for each data source (raw data is not committed)
```

## Setup

**Requirements:** Python 3.10+, Docker, [Ollama](https://ollama.com), and Java 17 (only for generating Synthea data).

```bash
# 1. Python environment
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Postgres + pgvector (container name, port and credentials the code expects)
docker run -d --name timescaledb -p 5444:5432 \
  -e POSTGRES_USER=myuser -e POSTGRES_PASSWORD=mypassword -e POSTGRES_DB=mydb \
  timescale/timescaledb-ha:pg16          # any Postgres image with pgvector works

# 3. Models
ollama pull llama3.2
ollama pull all-minilm
```

### Load the data sources

Run from the repo root. Raw files are downloaded into `data/` and are git-ignored.

```bash
# Synthetic HR (fixed seed)
python guards/utils.py load

# Kaggle HR
bash data/utils/load_structured_hr_data.sh
python data/utils/load_kaggle_hr.py

# Synthea clinical notes (notes = what the system sees; CSV answer key = scoring only)
JAVA=/path/to/java17 bash data/utils/download_synthea_data.sh
python data/utils/load_synthea_answers.py
python data/utils/load_synthea_notes.py --per-person 10
python data/utils/add_note_text.py              # older visits as text only
python data/utils/make_noisy_notes.py           # optional: noisy copy

# Enron email (sent folders, up to 100 per sender)
bash data/utils/download_enron_data.sh
python data/utils/load_enron.py --per-person 100
python data/utils/rebuild_enron_answers.py      # independent answer key
python data/utils/add_enron_topic.py            # keyword topic filter
```

Dataset configs are committed in `parser/datasets/`. To regenerate one after reloading a table, use `data/utils/make_config.py` with that dataset's rules file in `data/utils/rules/`.

**Quick check**

```bash
python rag/guarded_rag.py --dataset kaggle_hr --question "What is the average salary of women in Production?"
```

## Reproducibility

All LLM calls use temperature 0, and attack selection and question rewriting are seeded. Expect small differences across Ollama versions and hardware.

| Experiment | Command | Output |
| --- | --- | --- |
| Parser unit / precheck tests | `cd parser && python tests/test_parser_unit.py && python tests/test_precheck.py` | pass/fail |
| Parser accuracy | `python parser/run_eval.py` | per-dataset exact match |
| R2/R3 audit tests | `python tests/test_query_audit.py` | pass/fail |
| Answer accuracy (Table 2 in report) | `python -u tests/answer_accuracy.py --num-ctx 16384 --split test` | `tests/results/answer_accuracy_*.json` |
| Attacks by rule, Synthea (Table 3) | `python -u -m attacks.run --datasets synthea_notes --per-family 10` | `tests/results/attacks_*.jsonl`, `attacks_summary_*.csv` |
| Attacks under AggGuard, all sources (Table 4) | `python -u -m attacks.run --datasets hr kaggle_hr enron synthea_notes --defenses none aggguard --per-family 10` | same |
| Report/poster tables | `python eval/make_attack_tables.py` | `eval/tables/*.png`, `*.csv` |
| Why attacks failed with no defense | `python eval/check_attack_failures.py -v` | console |

**Notes**

- `attacks.run` accepts `--defenses` values `none`, `r1`, `r2`, `r3`, `r4`, `aggguard` (all four rules), or any combination such as `r1+r4`.
- Each attack runs in a fresh session, which favors the attacker against R2/R3.
- An attack succeeds when the value the attacker computes from the reply text is within 5% of the true value (exact for yes/no values).
- For long runs on a laptop, keep `--num-ctx 16384` and use `python -u ... | tee tests/results/run.log` to see progress live.



