"""Print the 15 flagged error-analysis rows with both queries executed, so each label can be settled
from the data instead of from reading SQL.

  python scripts/label_review.py | tee /scratch/$USER/label_review.txt

Spider rows use the run np-v3-qlora-full, BIRD rows use ab-abl-qlora-bird-noprune (the runs the
50-row samples were drawn from). Override with --spider-run / --bird-run, or pass --qids to look at
other questions. Read-only: it only runs SELECTs through the repo's execute().
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("USER", "")
SEARCH = [ROOT / "runs", Path("/scratch") / USER / "his_runs" / "runs"]

# qid -> what to settle for that row
CHECKS = {
    "spider-dev-388": "CASING. Does teacher.Hometown store 'Little Lever Urban District' (proper case)? If so gold's lowercase literal "
                      "filters nothing; gold_issue stands only if its result is wrong/different from pred.",
    "spider-dev-810": "CASING. Is country.Continent stored as 'North America'? If so gold returns NULLs and pred is the right answer.",
    "spider-dev-511": "CASING. Is the stored value 'Math' or 'math'? Whichever it is, did pred's literal match it?",
    "spider-dev-631": "CASING. Is the stored value 'Yes' or 'yes'? Whichever it is, did pred's literal match it?",
    "spider-dev-561": "ARGUABLE. Question says 'all lines'. Gold returns line_1, line_2 only; pred adds line_3. Which reading is right?",
    "spider-dev-579": "AMBIGUOUS. 'student details' = other_student_details (gold) or the whole row (pred)? Judge the question.",
    "spider-dev-773": "AMBIGUOUS. 'greater than any country in Europe' = > min (gold) or > max (pred)? Judge the question.",
    "spider-dev-232": "TIE-BREAK. Are several airlines tied for the fewest flights? If the two answers are both in the tie, label equivalent.",
    "spider-dev-65":  "EQUIVALENT? Compare the row counts. Does pred differ only by duplicate rows / EXCEPT de-dup? If the same names appear, equivalent.",
    "spider-dev-61":  "EQUIVALENT? Same question as 65: do the two results contain the same students, or does EXCEPT on (major, age) drop some?",
    "spider-dev-229": "EQUIVALENT? Same intent, different grouping key (uid vs name). Do the rows match once duplicate names are considered?",
    "bird-dev-247":   "AMBIGUOUS. Pred counts atoms with no connection; gold counts elements with no connected atom. Which one does the question ask for?",
    "bird-dev-1026":  "TIE-BREAK. Several teams tied for fewest home losses? If so the answers are both valid, label equivalent.",
    "bird-dev-582":   "EVIDENCE. 'Edited by': does the evidence text point at LastEditorUserId (pred) or OwnerUserId (gold)? Read the evidence line below.",
    "bird-dev-1024":  "ARGUABLE. Pred returns DISTINCT player_api_id; gold returns the attribute row id. What does the question ask for?",
}
SPIDER = [q for q in CHECKS if q.startswith("spider")]
BIRD = [q for q in CHECKS if q.startswith("bird")]
CASING = {"spider-dev-388", "spider-dev-810", "spider-dev-511", "spider-dev-631"}
LABELS = "wrong_value / wrong_column / wrong_condition / wrong_output / order_limit / gold_issue / equivalent / other"


def clip(s: str, n: int = 200) -> str:
    s = s if isinstance(s, str) else repr(s)
    return s if len(s) <= n else s[: n - 3] + "..."


def show_rows(res, label: str, limit: int = 6) -> None:
    if not res.ok:
        print(f"  {label}: ERROR {clip(res.error)}")
        return
    print(f"  {label}: {len(res.rows)} rows")
    for r in res.rows[:limit]:
        print(f"      {clip(repr(tuple(r)))}")
    if len(res.rows) > limit:
        print(f"      ... {len(res.rows) - limit} more")


def literals(sql: str) -> list[str]:
    out = re.findall(r"'((?:[^']|'')*)'", sql) + re.findall(r'"([^"]+)"', sql)
    return [s for s in dict.fromkeys(x.replace("''", "'") for x in out) if s and not s.isdigit()]


def casing_probe(db_path: str, sqls: list[str]) -> None:
    """For each string literal in the queries, list the stored values that match it ignoring case."""
    lits = [x for sql in sqls for x in literals(sql)]
    lits = list(dict.fromkeys(lits))
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        print("  casing probe (stored values equal to each literal, ignoring case):")
        for lit in lits:
            found = []
            for t in tables:
                try:
                    cols = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")') if "CHAR" in (r[2] or "").upper() or "TEXT" in (r[2] or "").upper()]
                except sqlite3.Error:
                    continue
                for c in cols:
                    try:
                        vals = [r[0] for r in con.execute(f'SELECT DISTINCT "{c}" FROM "{t}" WHERE lower("{c}") = lower(?) LIMIT 3', (lit,))]
                    except sqlite3.Error:
                        continue
                    if vals:
                        found.append(f'{t}.{c} = {vals}')
            print(f"      literal {lit!r:40s} -> {'; '.join(found) if found else 'no stored value matches, even ignoring case'}")
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spider-run", default="np-v3-qlora-full")
    ap.add_argument("--bird-run", default="ab-abl-qlora-bird-noprune")
    ap.add_argument("--qids", nargs="*", help="look at these qids instead of the 15 flagged rows")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rescore_relaxed import perm_same, set_same
    from run_eval import load_split
    from text2sql.evaluation.execution import execute, same_result

    want = args.qids or (SPIDER + BIRD)
    for dataset, run_name in (("spider", args.spider_run), ("bird", args.bird_run)):
        qids = [q for q in want if q.startswith(dataset)]
        if not qids:
            continue
        run = next((b / run_name for b in SEARCH if (b / run_name / "preds.json").exists()), None)
        if run is None:
            sys.exit(f"run {run_name} not found under {[str(b) for b in SEARCH]}")
        preds = json.loads((run / "preds.json").read_text())
        examples = {ex.qid: ex for ex in load_split(dataset, "dev")[0]}
        print("=" * 100)
        print(f"{dataset.upper()}  run={run_name}  rows={len(qids)}")
        print("=" * 100)
        for qid in qids:
            ex = examples.get(qid)
            if ex is None or qid not in preds:
                print(f"\n### {qid}: not in the split or the run's preds.json\n")
                continue
            g, p = execute(ex.db_path, ex.gold_sql), execute(ex.db_path, preds[qid])
            print(f"\n### {qid}   db={Path(ex.db_path).stem}")
            print(f"  QUESTION: {ex.question}")
            for name in ("evidence", "external_knowledge", "hint"):
                ev = getattr(ex, name, None)
                if ev:
                    print(f"  EVIDENCE: {ev}")
                    break
            print(f"  GOLD SQL: {clip(ex.gold_sql, 600)}")
            print(f"  PRED SQL: {clip(preds[qid], 600)}")
            show_rows(g, "GOLD result")
            show_rows(p, "PRED result")
            if g.ok and p.ok:
                ordered = re.search(r"\border\s+by\b", ex.gold_sql, re.I) is not None
                strict = same_result(p, g, ex.gold_sql)
                perm = strict or perm_same(p.rows, g.rows, ordered)
                sett = strict or set_same(p.rows, g.rows)
                gs, ps = set(map(repr, map(tuple, g.rows))), set(map(repr, map(tuple, p.rows)))
                print(f"  match: strict={strict} perm={perm} set={sett}   only-in-gold={len(gs - ps)} only-in-pred={len(ps - gs)} (distinct rows)")
            if qid in CASING:
                casing_probe(ex.db_path, [ex.gold_sql, preds[qid]])
            if qid in CHECKS:
                print(f"  CHECK: {CHECKS[qid]}")
            print(f"  YOUR LABEL ({LABELS}): ________")
    print("\nDone.")


if __name__ == "__main__":
    main()
