"""Shuffled sample of the residual error bucket, for human labeling.
python scripts/make_label_sample.py --run np-v3-qlora-full --bucket other --n 50
"""
import argparse
import csv
import random
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--bucket", required=True)  # other (Spider) or value_grounding (BIRD)
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

root = Path(__file__).resolve().parents[1] / "evaluations" / "error_analysis" / a.run
files = sorted(root.glob("*.csv"))
if not files:
    sys.exit(f"no CSV in {root}")
rows = list(csv.DictReader(open(files[0], newline="")))
if not rows:
    sys.exit("CSV is empty")
fields = list(rows[0].keys())
print("source:", files[0].name, "| columns:", fields, "| rows:", len(rows))
pool = [r for r in rows if r.get("auto_label") == a.bucket]
random.Random(a.seed).shuffle(pool)
pick = pool[: a.n]
for extra in ("human_label", "notes"):
    if extra not in fields:
        fields.append(extra)
out = root / f"label_sample_{a.bucket}.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(pick)
print(f"wrote {len(pick)} of {len(pool)} '{a.bucket}' rows to {out}")
