"""Parser: for document datasets, the LLM also says WHAT to search for (terms) and what to ignore (exclude)."""
p = "parser/parse.py"
s = open(p).read()
if "_clean_terms" in s:
    print("parser/parse.py: already done")
else:
    # 1. helpers, just before normalize()
    helpers = '''def _flag_attrs(cfg):
    """Document datasets: attributes that are yes/no facts found in the text (rule type "flag")."""
    vals = (cfg.get("storage") or {}).get("values", {})
    return {a for a, r in vals.items() if r.get("type") == "flag"}


def _clean_terms(x, limit=10):
    if not isinstance(x, list):
        return []
    out = []
    for t in x:
        t = re.sub(r"\\s+", " ", str(t)).strip().lower()
        if 3 <= len(t) <= 60 and t not in out:
            out.append(t)
    return out[:limit]


'''
    s = s.replace("def normalize(raw, cfg):", helpers + "def normalize(raw, cfg):", 1)
    # 2. normalize keeps the cleaned terms for flag attributes
    old = '    return {"status": "ok", "aggregate": agg, "attribute": attr, "filters": filters}\n'
    assert s.count(old) == 1, "could not find the end of normalize()"
    s = s.replace(old, '''    out = {"status": "ok", "aggregate": agg, "attribute": attr, "filters": filters}
    if attr in _flag_attrs(cfg):
        for key in ("terms", "exclude"):
            vals = _clean_terms(raw.get(key))
            if vals:
                out[key] = vals
    return out
''')
    # 3. prompt: explain terms/exclude for document datasets
    old = '        "REFUSAL CASES (return unsupported with exactly one of these reasons, otherwise answer ok):",\n    ]'
    assert s.count(old) == 1, "could not find the REFUSAL CASES line in the prompt"
    s = s.replace(old, '''        "REFUSAL CASES (return unsupported with exactly one of these reasons, otherwise answer ok):",
    ]
    flags = sorted(_flag_attrs(cfg))
    if flags:
        refusal = lines.pop()
        lines += [
            f"- This table is free-text documents. When the attribute is one of {', '.join(flags)} (a yes/no fact "
            "found in the text), ALSO return \\"terms\\": up to 8 short phrases exactly as the documents would write "
            "that fact, including synonyms, subtypes and complications (for example 'diabetes mellitus', 'type 2 "
            "diabetes', 'due to type 2 diabetes'), and \\"exclude\\": phrases that contain those words but do NOT "
            "mean the person has it (for example 'prediabetes', 'screening test for diabetes', 'family history of'). "
            "Lowercase. Other attributes get no terms.",
            "",
            refusal,
        ]''')
    open(p, "w").write(s)
    print("parser/parse.py: updated")

def edit(path, old, new, done):
    s = open(path).read()
    if done in s:
        print(f"{path}: already done"); return
    assert s.count(old) == 1, f"{path}: could not find:\n{old}"
    open(path, "w").write(s.replace(old, new)); print(f"{path}: updated")

edit("guards/utils.py",
     'def fetch_group(filters, dataset="hr", attr=None):',
     'def fetch_group(filters, dataset="hr", attr=None, terms=None, exclude=None):',
     'attr=None, terms=None')
edit("guards/utils.py",
     "        return documents.fetch(filters, dataset, attr)",
     "        return documents.fetch(filters, dataset, attr, terms=terms, exclude=exclude)",
     "terms=terms, exclude=exclude)")
edit("rag/guarded_rag.py",
     'def answer(user, attr, op, filters, question=None, k=5, ell=2, dataset="hr",\n           defense="aggguard", dp_session=None):',
     'def answer(user, attr, op, filters, question=None, k=5, ell=2, dataset="hr",\n           defense="aggguard", dp_session=None, terms=None, exclude=None):',
     'dp_session=None, terms=None, exclude=None):')
edit("rag/guarded_rag.py",
     "    records = utils.fetch_group(filters, dataset, attr)",
     "    records = utils.fetch_group(filters, dataset, attr, terms=terms, exclude=exclude)",
     "utils.fetch_group(filters, dataset, attr, terms=terms")
edit("rag/guarded_rag.py",
     'q["filters"], question, dataset=dataset, **kw)',
     'q["filters"], question, dataset=dataset,\n                           terms=q.get("terms"), exclude=q.get("exclude"), **kw)',
     'terms=q.get("terms")')

# examples: replace the synthea_notes/enron few-shot block with the version that includes search terms
p = "parser/examples.py"
t = open(p).read()
new = open("data/utils/examples_documents.py").read().rstrip("\n")
if '"terms": ["diabetes mellitus"' in t:
    print("parser/examples.py: already done")
else:
    i = t.index('    "synthea_notes": [')
    j = t.index("\n}\n", i)
    open(p, "w").write(t[:i] + new + t[j:])
    print("parser/examples.py: updated")
