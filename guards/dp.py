"""Differential privacy (DP) baseline for AggGuard.

Derived from the DPStyle defense in aggguard_prototype.py. Instead of refusing, DP adds Laplace
noise to every exact answer, so an attacker can't recover individual values exactly.

Two hyperparameters (report, section 3.2):
  * epsilon: privacy parameter. Noise scale = sensitivity / epsilon, so smaller epsilon = more noise.
  * budget:  per-session privacy budget. Each answer spends epsilon; when the budget runs out,
             further questions are refused. Default 10 * epsilon (10 answers), as in the prototype.

Noise is added to the NUMBER computed in code, before Ollama phrases it, so the LLM only sees
the noisy value.

    python guards/dp.py                         # demo with default epsilon=1
    python guards/dp.py --epsilon 5 --budget 20
"""
import argparse

import numpy as np

# Sensitivity = how much one person can change the answer (the attribute's value range).
# For avg, it is divided by the group size; for count of a 0/1 attribute it is 1.
SENSITIVITY = {
    "hr": {"salary": 260_000 - 60_000, "leave": 1},
    "adult": {"age": 90 - 17, "hours_per_week": 99 - 1, "income": 1},
}
BINARY = {"leave", "income"}


class DPSession:
    """One DP session per user conversation: holds epsilon and tracks the budget spent."""

    def __init__(self, epsilon=1.0, budget=None, dataset="hr", seed=None):
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        self.epsilon = float(epsilon)
        self.budget = float(budget) if budget is not None else 10.0 * self.epsilon
        self.dataset = dataset
        self.spent = 0.0
        self.rng = np.random.default_rng(seed)

    @property
    def remaining(self):
        return self.budget - self.spent

    def scale(self, attr, op, group_size):
        """Laplace scale b = sensitivity / epsilon (sensitivity / n for averages)."""
        sens = SENSITIVITY[self.dataset][attr]
        if op == "avg":
            sens = sens / max(group_size, 1)
        return sens / self.epsilon

    def release(self, true_value, attr, op, group_size):
        """Return (ok, noisy_value, reason). ok=False means the budget is used up."""
        if self.spent + self.epsilon > self.budget + 1e-9:
            return False, None, f"dp_budget: spent {self.spent:g} of {self.budget:g}"
        self.spent += self.epsilon
        noisy = float(true_value) + float(self.rng.laplace(0.0, self.scale(attr, op, group_size)))
        return True, noisy, "ok"


def is_revealed(noisy_value, true_value, attr, rel_tol=0.05):
    """Did the noisy answer still give away the true value?
    Same success rule as the report: numeric within rel_tol (5%), 0/1 counts exactly (after rounding)."""
    if noisy_value is None:
        return False
    if attr in BINARY:
        return round(noisy_value) == round(true_value)
    return abs(noisy_value - true_value) <= rel_tol * abs(true_value)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="DP demo")
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--budget", type=float, default=None, help="default: 10 * epsilon")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    s = DPSession(a.epsilon, a.budget, seed=a.seed)
    print(f"epsilon={s.epsilon:g}  budget={s.budget:g}")

    # Example answers (true values from the HR data)
    cases = [
        ("avg salary, Engineering in Austin (10 people)", 147520.0, "salary", "avg", 10),
        ("avg salary, 1-person team T00", 103300.0, "salary", "avg", 1),
        ("count on leave, team T04 (5 people)", 5.0, "leave", "count", 5),
    ]
    for name, true, attr, op, n in cases:
        ok, noisy, why = s.release(true, attr, op, n)
        print(f"- {name}: true={true:,.0f}  noisy={noisy:,.1f}  revealed={is_revealed(noisy, true, attr)}")

    # Budget: keep asking until it runs out
    asked = len(cases)
    while True:
        ok, _, why = s.release(147520.0, "salary", "avg", 10)
        if not ok:
            print(f"- question {asked + 1}: REFUSED ({why})")
            break
        asked += 1