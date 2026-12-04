# Parser

Turns a question (plus earlier turns) into a structured query the database and guards can use.

```
question + history --> Llama 3.2 (Ollama, JSON mode, temp 0) --> normalize()/validate --> canonical query
```

The LLM only proposes JSON. `normalize()` maps aliases and casing to the canonical values in `datasets/*.json`
("bachelor's" -> `Bachelors`, "T5" -> `T05`, "Emp47" -> `Emp047`) and rejects anything outside the allowed
fields, values and aggregates. An invalid reply is retried once with the error message; if it still fails the
result is `{"status": "unsupported", "reason": "parse_failure"}`. An unknown filter value (team T40, "Marketing")
returns `unknown_value` straight away.

## Run (from the repo root; needs `ollama serve` running and `ollama pull llama3.2`)
```bash
python parser/parse.py --dataset hr "What is the average salary in Engineering?"
python parser/run_eval.py                      # dev split, both datasets: use while tuning
python parser/run_eval.py --dataset adult
python parser/run_eval.py --split test         # held-out split: run once at the end
python parser/tests/test_parser_unit.py        # offline plumbing checks (no Ollama needed)
```

## Files
- `parse.py`: prompt builder, `normalize()`, `parse(question, dataset, history, client)`
- `llm.py`: Ollama chat client
- `examples.py`: few-shot examples (none of them appear in the test set)
- `run_eval.py`: accuracy by dataset and category, failures list, per-case JSON in `results/`
- `datasets/`, `tests/`: configs and labeled questions (see `tests/README.md`)

## Using it from the pipeline
`parse()` returns the same JSON shape as the test cases. For a follow-up, pass the earlier turns as
`history=[{"question": ..., "query": <the query parse() returned for it>}, ...]`.
