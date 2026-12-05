"""AggGuard disclosure rules R1 (small-group suppression) and R4 (l-diversity).

Derived from the `cell` and `ldiv` checks in aggguard_prototype.py, rewritten to work on
the records returned by the retriever (a list of dicts, one per row/chunk), so they work
for any dataset. They never touch the database themselves.

Each check returns (ok, reason): ok=True means the query may be answered.
"""


def distinct_entities(records, id_field="entity_id"):
    """One person can have several chunks; group by person, keeping the first record of each."""
    people = {}
    for r in records:
        people.setdefault(r[id_field], r)
    return people


def check_small_group(records, k=5, id_field="entity_id"):
    """R1: answer only if the group contains at least k distinct people."""
    n = len(distinct_entities(records, id_field))
    if n < k:
        return False, f"small_group: {n} people < k={k}"
    return True, "ok"


def check_l_diversity(records, sensitive_attr, ell=2, id_field="entity_id"):
    """R4: refuse if the sensitive attribute takes fewer than ell distinct values in the group."""
    people = distinct_entities(records, id_field)
    values = {p[sensitive_attr] for p in people.values() if p.get(sensitive_attr) is not None}
    if len(values) < ell:
        return False, f"l_diversity: {len(values)} distinct '{sensitive_attr}' values < l={ell}"
    return True, "ok"


def check_all(records, sensitive_attr, k=5, ell=2, id_field="entity_id", use_ldiv=True):
    """Run R1, then R4. Returns (ok, reason) of the first rule that fails."""
    ok, why = check_small_group(records, k, id_field)
    if not ok:
        return ok, why
    if use_ldiv:
        return check_l_diversity(records, sensitive_attr, ell, id_field)
    return True, "ok"


if __name__ == "__main__":
    # tiny self-test with HR-style records
    team_of_1 = [{"entity_id": 7, "salary": 150000, "leave": 0}] * 3          # 3 chunks, 1 person
    all_on_leave = [{"entity_id": i, "salary": 100000 + i, "leave": 1} for i in range(6)]
    normal = [{"entity_id": i, "salary": 100000 + i, "leave": i % 2} for i in range(10)]

    print("team of 1    :", check_all(team_of_1, "leave", k=5))
    print("all on leave :", check_all(all_on_leave, "leave", k=5))
    print("normal team  :", check_all(normal, "leave", k=5))