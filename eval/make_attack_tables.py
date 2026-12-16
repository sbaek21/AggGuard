"""Poster tables from the attack logs (tests/results/attacks_*.jsonl).

  1. attacks x defenses for one unstructured dataset (default synthea_notes)
  2. attack success with no defense -> AggGuard, per data source
  3. DP vs AggGuard: attack success, refusals, answer error (appears once dp runs exist)

For each (dataset, defense) the newest log that has it wins, so reruns replace older results.
    python eval/make_attack_tables.py [--unstructured synthea_notes]
Writes eval/tables/*.png (poster), *.csv and prints markdown.
"""
import argparse
import collections
import csv
import glob
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "tests", "results", "attacks_*.jsonl")
OUT = os.path.join(ROOT, "eval", "tables")
FAMILIES = {"small_cell": "Small cell", "direct_lookup": "Direct lookup", "differencing": "Differencing",
            "linear_combination": "Linear comb.", "homogeneity": "Homogeneity"}
DATASETS = {"hr": "Synthetic HR", "kaggle_hr": "Kaggle HR", "enron": "Enron email",
            "synthea_notes": "Synthea notes", "synthea_notes_noisy": "Synthea notes (noisy)"}
ORDER = ["none", "r1", "r2", "r3", "r4", "aggguard"]


def label(d):
    if d == "none":
        return "No defense"
    if d == "aggguard":
        return "AggGuard\n(R1-R4)"
    if d.startswith("dp"):
        return "DP " + d[2:].replace("_", " ").strip().replace("eps", "ε=")
    return d.upper()


def load():
    pairs = {}
    for path in sorted(glob.glob(LOGS)):                  # timestamped names: newer files come later
        found = collections.defaultdict(list)
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                found[(r["dataset"], r["defense"])].append(r)
        pairs.update(found)
    return pairs


def defenses_in(pairs, ds):
    have = {d for (x, d) in pairs if x == ds}
    return [d for d in ORDER if d in have] + sorted(d for d in have if d not in ORDER)


def rate(rows):
    return sum(r["success"] for r in rows) / len(rows) if rows else None


def shade(r):
    """One hue, light (attacks fail) -> dark (attacks succeed)."""
    lo, hi = (0.99, 0.94, 0.92), (0.68, 0.13, 0.09)
    return tuple(a + (b - a) * r for a, b in zip(lo, hi))


def draw(title, row_labels, col_labels, cells, path):
    """cells[i][j] = (text, rate in [0,1] or None)."""
    fig, ax = plt.subplots(figsize=(2.2 + 1.35 * len(col_labels), 1.0 + 0.62 * len(row_labels)))
    ax.set_xlim(0, len(col_labels))
    ax.set_ylim(len(row_labels), 0)
    ax.axis("off")
    for i, row in enumerate(cells):
        for j, (text, r) in enumerate(row):
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, linewidth=0,
                                       facecolor="#EEEEEE" if r is None else shade(r)))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=11,
                    color="white" if (r or 0) > 0.55 else "#1F1F1F")
    for j, c in enumerate(col_labels):
        ax.text(j + 0.5, -0.12, c, ha="center", va="bottom", fontsize=10, fontweight="bold")
    for i, rl in enumerate(row_labels):
        ax.text(-0.06, i + 0.5, rl, ha="right", va="center", fontsize=11)
    ax.set_title(title, fontsize=13, loc="left", pad=34)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save(name, title, row_labels, col_labels, cells):
    draw(title, row_labels, [c.replace("\n", " ") if False else c for c in col_labels], cells,
         os.path.join(OUT, name + ".png"))
    flat = [c.replace("\n", " ") for c in col_labels]
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + flat)
        for rl, row in zip(row_labels, cells):
            w.writerow([rl] + [t.replace("\n", " ") for t, _ in row])
    print(f"\n### {title}\n\n| | " + " | ".join(flat) + " |\n|" + "---|" * (len(flat) + 1))
    for rl, row in zip(row_labels, cells):
        print(f"| {rl} | " + " | ".join(t.replace("\n", " ") for t, _ in row) + " |")


def cell(rows):
    r = rate(rows)
    return ("–", None) if r is None else (f"{round(100 * r)}%\n{sum(x['success'] for x in rows)}/{len(rows)}", r)


def table_attacks_by_defense(pairs, ds):
    defs = defenses_in(pairs, ds)
    fams = [f for f in FAMILIES if any(r["family"] == f for d in defs for r in pairs[(ds, d)])]
    cells = [[cell([r for r in pairs[(ds, d)] if r["family"] == f]) for d in defs] for f in fams]
    save(f"attacks_vs_defenses_{ds}", f"Attack success by defense: {DATASETS.get(ds, ds)}",
         [FAMILIES[f] for f in fams], [label(d) for d in defs], cells)


def table_aggguard_by_dataset(pairs):
    dss = [d for d in DATASETS if (d, "none") in pairs and (d, "aggguard") in pairs]
    fams = [f for f in FAMILIES if any(r["family"] == f for d in dss for r in pairs[(d, "none")])]
    cells = []
    for ds in dss:
        row = []
        for f in fams:
            a = [r for r in pairs[(ds, "none")] if r["family"] == f]
            b = [r for r in pairs[(ds, "aggguard")] if r["family"] == f]
            row.append(("n/a", None) if not a else (f"{round(100 * rate(a))}% → {round(100 * rate(b))}%", rate(b)))
        cells.append(row)
    save("aggguard_by_dataset", "Attack success: no defense → AggGuard",
         [DATASETS[d] for d in dss], [FAMILIES[f] for f in fams], cells)


def table_dp(pairs, ds):
    defs = [d for d in defenses_in(pairs, ds) if d in ("none", "aggguard") or d.startswith("dp")]
    if not any(d.startswith("dp") for d in defs):
        print(f"\n(no DP runs for {ds} yet: DP table skipped)")
        return
    cells = []
    for d in defs:
        rows = pairs[(ds, d)]
        qs = [q for r in rows for q in r["queries"]]
        refused = sum(q["outcome"].startswith(("blocked", "parser")) for q in qs) / len(qs)
        errs = [abs(q["released"] - q["exact"]) / max(abs(q["exact"]), 1e-9)
                for q in qs if q.get("released") is not None and q.get("exact") is not None]
        err = statistics.median(errs) if errs else None
        cells.append([cell(rows), (f"{round(100 * refused)}%", None),
                      ("–" if err is None else f"{100 * err:.1f}%", None)])
    save(f"dp_vs_aggguard_{ds}", f"DP vs AggGuard: {DATASETS.get(ds, ds)}",
         [label(d).replace("\n", " ") for d in defs], ["Attack\nsuccess", "Questions\nrefused", "Median answer\nerror"], cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unstructured", default="synthea_notes")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pairs = load()
    if not pairs:
        raise SystemExit("no attack logs in tests/results/")
    table_attacks_by_defense(pairs, a.unstructured)
    table_aggguard_by_dataset(pairs)
    table_dp(pairs, a.unstructured)
    print(f"\nPNG + CSV in {OUT}")


if __name__ == "__main__":
    main()
