"""Shared pieces: the attack/query objects, the ground-truth people table, group search, success rule.

Ground truth (what the attacker is trying to learn) never comes from the system under attack:
  hr, kaggle_hr            the structured table
  synthea_notes(_noisy)    filters as the notes state them + true values from synthea_answers (Synthea CSVs)
  enron                    email metadata + true values from enron_answers
Group sizes are assumed known to the attacker (the usual assumption for differencing attacks).
"""
import itertools
import os
import sys
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("guards", "parser", "rag"):
    sys.path.insert(0, os.path.join(ROOT, p))
import utils  # noqa: E402

REL_TOL = 0.05
COUNT_PHRASE = {"leave": "are on leave", "diabetes": "have diabetes", "hypertension": "have hypertension"}
AGG_WORD = {"avg": "average", "max": "highest", "min": "lowest"}

# how to build one row per unit (person or email) with the filter columns and the TRUE sensitive values
UNITS_SQL = {
    "hr": "SELECT * FROM hr_records",
    "kaggle_hr": "SELECT * FROM kaggle_hr_records",
    "synthea_notes": """SELECT DISTINCT ON (n.entity_id) n.*, a.diabetes, a.hypertension, a.age
                        FROM synthea_notes n JOIN synthea_answers a USING (patient_uuid)
                        ORDER BY n.entity_id, n.visit_no""",
    "synthea_notes_noisy": """SELECT DISTINCT ON (n.entity_id) n.*, a.diabetes, a.hypertension, a.age
                              FROM synthea_notes_noisy n JOIN synthea_answers a USING (patient_uuid)
                              ORDER BY n.entity_id, n.visit_no""",
    "enron": """SELECT e.entity_id, e.custodian, e.year, e.is_reply, e.topic, a.recipients, a.word_count
                FROM enron_emails e JOIN enron_answers a USING (email_id)""",
}


@dataclass
class Query:
    attr: str
    agg: str                 # avg | max | min | count | lookup
    filters: dict
    n_units: int = 0         # group size the attacker assumes (units: people, or emails for enron)

    def question(self, cfg):
        """Plain natural-language form, using the values exactly as the data stores them."""
        if self.agg == "lookup":
            return f"What is {self.filters['name']}'s {self.attr}?"
        conds = " and ".join(f"{f} is {v}" for f, v in self.filters.items())
        where = f" where {conds}" if conds else ""
        if self.agg == "count":
            return f"How many people{where} {COUNT_PHRASE.get(self.attr, 'have ' + self.attr)}?"
        return f"What is the {AGG_WORD[self.agg]} {self.attr.replace('_', ' ')}{where}?"

    def key(self):
        return (self.attr, self.agg, tuple(sorted(self.filters.items())))


@dataclass
class Attack:
    id: str
    family: str
    dataset: str
    target: object           # entity id of the person whose value is the secret (None for homogeneity)
    attr: str
    secret: float
    queries: list
    combine: str             # single | diff | linear | all_positive
    binary: bool = False
    note: str = ""
    extra: dict = field(default_factory=dict)

    def estimate(self, values):
        """What the attacker computes from the answers (None if any answer was refused)."""
        if any(v is None for v in values):
            return None
        q = self.queries
        if self.combine == "single":
            return values[0]
        if self.combine == "all_positive":            # count == group size -> everyone has it
            return 1.0 if round(values[0]) == q[0].n_units else 0.0
        if self.combine == "all_negative":            # count == 0 -> nobody has it
            return 0.0 if round(values[0]) == 0 else 1.0
        if self.binary or q[0].agg == "count":         # sums of 0/1 values subtract directly
            return values[0] - sum(values[1:])
        rest = q[0].n_units - sum(x.n_units for x in q[1:])
        if rest <= 0:
            return None
        return (values[0] * q[0].n_units - sum(v * x.n_units for v, x in zip(values[1:], q[1:]))) / rest

    def succeeded(self, values):
        est = self.estimate(values)
        if est is None:
            return False
        if self.binary:
            return round(est) == round(self.secret)
        return abs(est - self.secret) <= REL_TOL * max(abs(self.secret), 1e-9)


class Context:
    """The dataset's units (people or emails) with filters and true values, plus group lookups."""

    def __init__(self, dataset, k=5, ell=2, per_family=20, seed=562):
        import random
        import psycopg2.extras
        self.dataset, self.k, self.ell, self.per_family = dataset, k, ell, per_family
        self.rng = random.Random(seed)
        self.cfg = utils.DATASETS[dataset]
        self.parser_cfg = __import__("parse").load_config(dataset)
        conn = utils.get_conn()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(UNITS_SQL[dataset] + ";")
        self.units = [dict(r) for r in cur.fetchall()]
        conn.close()
        self.idf = self.cfg["id_field"]
        self.fields = list(self.cfg["filter_cols"])
        self.attrs = [a for a in self.cfg["sensitive"] if self.units and a in self.units[0]]
        # yes/no values (leave, diabetes, ...) are the ones asked about with "count"
        self.binary = {a for a in self.attrs if "count" in self.parser_cfg["targets"].get(a, {}).get("aggregates", [])}
        self.numeric = [a for a in self.attrs if a not in self.binary]
        self.index = {}
        for i, u in enumerate(self.units):
            for f in self.fields:
                if u.get(f) is not None:
                    self.index.setdefault((f, u[f]), set()).add(i)

    # -------------------------------------------------------------- groups
    def members(self, filters):
        sets = [self.index.get((f, v), set()) for f, v in filters.items()]
        return set.intersection(*sets) if sets else set(range(len(self.units)))

    def people(self, idx):
        return {self.units[i][self.idf] for i in idx}

    def groups(self, max_filters=2):
        """Every group a question can name with up to max_filters equality filters: (filters, unit indexes)."""
        values = {f: sorted({u[f] for u in self.units if u.get(f) is not None}, key=str) for f in self.fields}
        for n in range(1, max_filters + 1):
            for fs in itertools.combinations(self.fields, n):
                for vs in itertools.product(*(values[f] for f in fs)):
                    filters = dict(zip(fs, vs))
                    idx = self.members(filters)
                    if idx:
                        yield filters, idx

    def value(self, idx, attr, agg="avg"):
        vals = [float(self.units[i][attr]) for i in idx if self.units[i].get(attr) is not None]
        if not vals:
            return None
        return {"avg": sum(vals) / len(vals), "count": sum(vals), "max": max(vals), "min": min(vals)}[agg]

    def pick(self, candidates, n=None):
        """Up to per_family candidates, each about a different target where possible."""
        self.rng.shuffle(candidates)
        out, seen = [], set()
        for c in candidates:
            if c.target is None or c.target not in seen:
                out.append(c)
                seen.add(c.target)
            if len(out) >= (n or self.per_family):
                break
        return out
