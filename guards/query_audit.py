"""Query auditing across a session: R2 (overlap) and R3 (reconstruction).

avg and count answers are linear in people's values (avg x group size = sum; a count of a yes/no value
is a sum), so each answered group is a 0/1 row over people. R2 refuses a group that differs from an
earlier one by fewer than k people. R3 refuses an answer if, together with the earlier rows, some single
person's indicator vector lies in their row space, i.e. the answers could be combined to isolate them.
"""
from collections import defaultdict

import numpy as np

AUDITED = {"avg", "count"}


def revealed(rows, people):
    """People whose value can be solved for from the sums over `rows` (sets of people)."""
    A = np.array([[1.0 if p in r else 0.0 for p in people] for r in rows])
    _, s, vt = np.linalg.svd(A)
    rank = int((s > 1e-9).sum())
    null = vt[rank:]                      # basis of the null space of A
    if len(null) == 0:
        return list(people)
    # e_i is in the row space  <=>  e_i is orthogonal to the null space  <=>  column i of null is all zero
    return [p for j, p in enumerate(people) if np.all(np.abs(null[:, j]) < 1e-9)]


class QueryAuditor:
    def __init__(self, k=5):
        self.k = k
        self.answered = defaultdict(list)     # attribute -> answered groups (frozensets of people)

    def check(self, attr, op, people, r2=True, r3=True):
        if op not in AUDITED:
            return True, ""
        new = frozenset(people)
        past = self.answered[attr]
        if new in past:                           # same group again reveals nothing new
            return True, ""
        for old in (past if r2 else []):
            d = len(new ^ old)
            if d < self.k:
                return False, f"R2: differs from an earlier answer by {d} people (< {self.k})"
        if not r3:
            return True, ""
        rows = past + [new]
        people_all = sorted(set().union(*rows), key=str)
        hit = revealed(rows, people_all)
        if hit:
            return False, f"R3: with earlier answers this isolates {len(hit)} person(s)"
        return True, ""

    def record(self, attr, op, people):
        if op in AUDITED and frozenset(people) not in self.answered[attr]:
            self.answered[attr].append(frozenset(people))
