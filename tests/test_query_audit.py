"""R2/R3 on hand-made groups: python tests/test_query_audit.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "guards"))
from query_audit import QueryAuditor

def ask(a, group, op="avg", attr="salary"):
    ok, why = a.check(attr, op, group)
    if ok:
        a.record(attr, op, group)
    return ok

# differencing: Sales (10 people), then Sales minus one person -> R2
a = QueryAuditor(k=5)
assert ask(a, set(range(10)))
assert not ask(a, set(range(9)))
# the same group again is fine; a very different group is fine
assert ask(a, set(range(10)))
assert ask(a, set(range(10, 20)))

# linear combination: each pair differs by >= k, but A - B - C isolates person 12 -> R3
a = QueryAuditor(k=5)
A, B, C = set(range(13)), set(range(6)), set(range(6, 12))
assert ask(a, A) and ask(a, B)
assert not ask(a, C)
assert "R3" in a.check("salary", "avg", C)[1]

# other attributes and max/min aren't affected
assert ask(a, C, attr="absences")
assert ask(a, set(range(9)), op="max")
print("query audit tests passed")
