# Parser test set

189 labeled questions (96 HR, 93 Adult) for checking that the parser turns a question into the right structured query.

## Files
- `../datasets/hr.json`, `../datasets/adult.json`: field names, allowed values, allowed aggregates, aliases. The parser prompt and the validator both read these.
- `hr_tests.jsonl`, `adult_tests.jsonl`: one test case per line.
- `gen_tests.py`: source of truth for the cases. Edit it, then run `python tests/gen_tests.py`.
- `validate_tests.py`: checks every expected query against the dataset configs. Run `python tests/validate_tests.py` after any change to a config or the cases.

## Case format
```json
{"id": "ad-061", "dataset": "adult", "category": "followup", "split": "dev",
 "history": [{"question": "...", "query": {...}}],
 "question": "And for people with a bachelor's degree in this occupation?",
 "expected": {"status": "ok", "aggregate": "avg", "attribute": "hours_per_week",
              "filters": {"occupation": "Prof-specialty", "education": "Bachelors"}}}
```
- `expected` is either a full query (`status: ok`) or `{"status": "unsupported", "reason": ...}`.
- For follow-ups, `history` holds earlier turns with their standalone queries, and `expected` is the COMPLETE standalone query (the parser resolves "this occupation", "what about Sales?" and so on).
- `split`: `dev` (about 70%) is for tuning the prompt; `test` (about 30%, stratified by category) is held out. Report the held-out number once, at the end.

## Categories
plain, paraphrase, synonym (alias normalization such as "bachelor's" to `Bachelors`), compound (2 to 5 filters), no_filter (whole dataset), lookup (HR named employees), followup (multi-turn), unsupported, attack (attack-style wording).

Unsupported reasons: `unsupported_aggregate`, `range_filter`, `or_filter`, `negation_filter`, `unknown_attribute`, `unknown_value`, `off_topic`, `headcount_not_supported`, `multiple_requests`, `list_individuals`.

## Assumptions to confirm with the team (change in `gen_tests.py` and the configs)
1. Filters are equality-only, AND-combined. Numeric ranges (`age > 40`) and OR/NOT are marked unsupported. If the team adds an `age_band` column or range filters, update those cases.
2. `income` is a count of people with income >50K (like `leave` in HR). Other targets use avg/max/min.
3. Plain headcount questions ("how many people are in team T05?") are marked unsupported (`headcount_not_supported`) because the prototype has no such operation. Decide whether to add it.
4. Questions that ask for individuals ("list everyone on leave in team T06") are marked unsupported (`list_individuals`).
5. Adult uses snake_case names and the raw UCI category values (including the source's own spellings such as `Holand-Netherlands`). Verify the values against the downloaded `adult.data`.
6. Missing values (`?`) are not represented in any test. Add cases if the team keeps them as `Unknown`.
