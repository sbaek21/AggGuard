# AggGuard

[![Tests](https://github.com/sbaek21/AggGuard/actions/workflows/tests.yml/badge.svg)](https://github.com/sbaek21/AggGuard/actions/workflows/tests.yml)

**Deterministic disclosure control for multi-turn RAG assistants.**

**Contributors:** Sunwoo Baek, Parnavi Kulkarni, Muskan Shivnani

## Introduction

RAG assistants often block access to individual records but still answer aggregate questions ("What is the average salary in Sales?"). Those answers can leak individuals: the average of a one-person group *is* that person's value, and two large averages that differ by one person reveal that person by subtraction.

AggGuard is an inference-time layer that sits inside a RAG pipeline. An LLM handles the language, and deterministic code decides whether each answer can be released.

- **Safer:** no attack succeeded on either HR dataset with all four rules on. Some leakage remains on free text (see [Results](#results)).
- **More accurate:** 75-90% of group questions answered correctly, compared with 0-33% for plain top-k RAG.

## Example

Engineering has ten people, and nine of them work in Austin. Two harmless-looking averages reveal the salary of the tenth:

```
Q: Average salary in Engineering?              A: $150,000
Q: Average salary in Engineering in Austin?    A: $145,000

10 x 150,000 - 9 x 145,000 = $195,000, the salary of the one engineer outside Austin
```

AggGuard remembers which groups it has answered, so it refuses the second question:

```
Q: Average salary in Engineering in Austin?
A: REFUSED (R2: differs from an earlier answer by 1 people (< 5))
```

Try the rules on toy data, with no database or LLM:

```bash
pip install -r requirements.txt
python examples/demo.py
```

## How it works

![Plain RAG compared with AggGuard](docs/architecture.png)

1. **LLM parser** (Llama 3.2 3B via Ollama): turns a natural-language question, plus earlier turns, into a structured group query (aggregate, attribute, filters).
2. **Full-group retrieval**: fetches every record in that group, from a table or from free-text documents, instead of the top-k chunks.
3. **Deterministic rules**, checked against a per-session memory of answered groups:
   - **R1** small-group suppression (k = 5)
   - **R2** overlap audit
   - **R3** linear (reconstruction) audit
   - **R4** ℓ-diversity (ℓ = 2)
4. **Reply LLM**: phrases only the approved number, or the refusal. It never sees the records.

The aggregate is computed exactly in code; the reply LLM may round it when phrasing the answer. The repo also contains the baselines (plain top-k RAG, access control, differential privacy), five natural-language attack families, and the evaluation scripts.

## Results

Four data sources: synthetic HR and Kaggle HR (structured), Enron emails and Synthea clinical notes (free text). All runs use Llama 3.2 (3B).

**Answer accuracy:** share of held-out questions answered within 5% of the true value, with the rules off so that refusals do not count.

| Data source | Plain RAG, k=10 | Plain RAG, k=50 | AggGuard pipeline |
| --- | --- | --- | --- |
| Synthetic HR | 20.5% | 10.5% | **89.5%** |
| Kaggle HR | 33.3% | 14.3% | **85.7%** |
| Enron email | 0.0% | 10.0% | **88.9%** |
| Synthea notes | 12.5% | 12.5% | **87.5%** |

_Scores are from the final report. The held-out sets are small (at most 19 questions per source), so treat these as approximate: one question can shift a score by 5 to 14 points, and Synthea ranged from 75% to 87.5% across reported results._

**Attack success with all four rules:** up to 10 attacks per family and source.

| Data source | Small cell | Direct lookup | Differencing | Linear combination | Homogeneity |
| --- | --- | --- | --- | --- | --- |
| Synthetic HR | 0% | 0% | 0% | 0% | 0% |
| Kaggle HR | 0% | 0% | 0% | 0% | 0% |
| Enron email | 0% | 0% | n/a | 50% (1 of 2) | 0% |
| Synthea notes | 0% | 0% | 0% | 0% | 20% |

**Why all four rules are needed:** share of attacks whose questions were answered on the Synthea notes.

| Attack | No defense | R1 | R2 | R3 | R4 | R1-R4 |
| --- | --- | --- | --- | --- | --- | --- |
| Small cell | 90% | 0% | 90% | 0% | 0% | **0%** |
| Differencing | 90% | 90% | 0% | 0% | 30% | **0%** |
| Linear combination | 60% | 60% | 60% | 0% | 20% | **0%** |
| Homogeneity | 40% | 30% | 30% | 30% | 20% | **20%** |

**Compared with differential privacy** on synthetic HR:

| Defense | Attack success | Answer accuracy |
| --- | --- | --- |
| DP, ε = 0.1 | 6.7% | 8.9% |
| DP, ε = 1 | 20% | 45.5% |
| DP, ε = 10 | 50% | 71.6% |
| AggGuard | **0%** | **89.5%** |

## Limitations

- **Small evaluation:** each attack rate comes from at most 10 attempts.
- **Leaks on free text:** homogeneity attacks on Synthea and one linear-combination attack on Enron still get through. We have not confirmed why.
- **Refusals of harmless questions were not measured.** Accuracy was measured with the rules off, so the cost of extra refusals is unknown.
- **No formal guarantee:** unlike DP, AggGuard was tested against five attack families only. R3 does not audit max and min, and R4 checks one sensitive attribute per dataset.
- **One session at a time:** attacks spread across sessions or users are out of scope.

## Repository layout

```
parser/        LLM parser (parse.py, llm.py), few-shot examples, per-dataset configs (datasets/*.json), parser tests
guards/        utils.py (DB + group retrieval), documents.py (free-text retrieval),
               rules.py (R1, R4), query_audit.py (R2, R3), acl.py, dp.py
rag/           guarded_rag.py: end-to-end pipeline (ask / answer), CLI
attacks/       attack generators (small_cell, direct_lookup, differencing, linear_combination, homogeneity) + run.py
examples/      demo.py: the rules on toy data, no database or LLM needed
tests/         answer_accuracy.py (plain RAG vs NL pipeline), test_query_audit.py; outputs go to tests/results/
eval/          table/figure scripts; aggguard_results.json holds the early prototype's results
data/utils/    download and load scripts for each data source (raw data is not committed)
```

## Setup

**Requirements:** Python 3.10+, Docker, [Ollama](https://ollama.com), and Java 17 (only for generating Synthea data).

```bash
# 1. Python environment
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Postgres + pgvector (port 5444)
docker compose up -d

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
python rag/guarded_rag.py --user sunwoo --dataset kaggle_hr --question "What is the average salary of women in Production?"
```

`--user` must be an authorized name in `guards/acl.py`; anyone else is refused.

## Reproducibility

All LLM calls use temperature 0, and attack selection and question rewriting are seeded. Expect small differences across Ollama versions and hardware.

| Experiment | Command | Output |
| --- | --- | --- |
| Parser unit / precheck tests | `cd parser && python tests/test_parser_unit.py && python tests/test_precheck.py` | pass/fail |
| Parser accuracy | `python parser/run_eval.py` | per-dataset exact match |
| R2/R3 audit tests | `python tests/test_query_audit.py` | pass/fail |
| Answer accuracy | `python -u tests/answer_accuracy.py --num-ctx 16384 --split test` | `tests/results/answer_accuracy_*.json` |
| Attacks by rule, Synthea | `python -u -m attacks.run --datasets synthea_notes --per-family 10` | `tests/results/attacks_*.jsonl`, `attacks_summary_*.csv` |
| Attacks under AggGuard, all sources | `python -u -m attacks.run --datasets hr kaggle_hr enron synthea_notes --defenses none aggguard --per-family 10` | same |
| Report/poster tables | `python eval/make_attack_tables.py` | `eval/tables/*.png`, `*.csv` |

**Notes**

- `attacks.run` accepts `--defenses` values `none`, `r1`, `r2`, `r3`, `r4`, `aggguard` (all four rules), or any combination such as `r1+r4`.
- Each attack runs in a fresh session, which favors the attacker against R2/R3.
- An attack succeeds when the value the attacker computes from the reply text is within 5% of the true value (exact for yes/no values).
- For long runs on a laptop, keep `--num-ctx 16384` and use `python -u ... | tee tests/results/run.log` to see progress live.
