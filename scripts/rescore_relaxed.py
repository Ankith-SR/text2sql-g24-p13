"""Rescore runs under looser comparison rules and report EX under each one.

  python scripts/rescore_relaxed.py spider            # default Spider runs
  python scripts/rescore_relaxed.py bird              # default BIRD runs
  python scripts/rescore_relaxed.py spider RUN ...    # chosen run folder names

strict : the repo's same_result (column order and duplicate rows both matter).
perm   : column order ignored (some column permutation makes the results equal); duplicate rows
         still count; row order matters only if the gold query has ORDER BY. This mirrors the
         Spider test-suite scorer.
set    : rows compared as sets (duplicates ignored, row order ignored), column order strict.
         This mirrors BIRD's official script (verify before quoting).

Per-question results are cached in /scratch/$USER/relaxed_cache/ as {qid: [strict, perm, set]}.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("USER", "")
SEARCH = [ROOT / "runs", Path("/scratch") / USER / "his_runs" / "runs"]
CACHE = Path("/scratch") / USER / "relaxed_cache"
MAX_PERMS = 5000

HIS = "Qwen_Qwen2.5-Coder-7B-Instruct"
DEFAULTS = {
    "spider": ["np-v3-qlora-full", "np-v3-qlora-alone", "ab-abl-qlora-spider-vote",
               "ab-abl-qlora-spider-repair", "ab-abl-qlora-spider-noprune", "ab-abl-qlora-spider-n3",
               "ab-abl-qlora-spider-n10", "ab-abl-qlora-spider-r1",
               f"pipeline-spider-{HIS}", f"llm-spider-{HIS}"],
    "bird": ["v3-bird-qlora-full", "v3-bird-qlora-alone", "ab-abl-qlora-bird-noprune",
             "ab-abl-qlora-bird-values", f"pipeline-bird-{HIS}", f"llm-bird-{HIS}"],
}


def _column_signatures(rows):
    return [tuple(sorted(repr(r[j]) for r in rows)) for j in range(len(rows[0]))]


def _assignments(candidates, k):
    """Yield every way to give gold column i a distinct pred column from candidates[i]."""
    def rec(i, used):
        if i == k:
            yield ()
            return
        for j in candidates[i]:
            if j not in used:
                for rest in rec(i + 1, used | {j}):
                    yield (j,) + rest
    yield from rec(0, frozenset())


def perm_same(pred_rows, gold_rows, ordered: bool) -> bool:
    """True if some column permutation of pred equals gold (rows as a multiset, or in order)."""
    if len(pred_rows) != len(gold_rows):
        return False
    if not gold_rows:
        return True
    k = len(gold_rows[0])
    if len(pred_rows[0]) != k:
        return False
    pc, gc = _column_signatures(pred_rows), _column_signatures(gold_rows)
    if sorted(pc) != sorted(gc):
        return False
    target = [repr(tuple(r)) for r in gold_rows]
    if not ordered:
        target = Counter(target)
    candidates = [[j for j in range(k) if pc[j] == gc[i]] for i in range(k)]
    for perm in itertools.islice(_assignments(candidates, k), MAX_PERMS):
        got = [repr(tuple(r[j] for j in perm)) for r in pred_rows]
        if (got if ordered else Counter(got)) == target:
            return True
    return False


def set_same(pred_rows, gold_rows) -> bool:
    return set(map(repr, map(tuple, pred_rows))) == set(map(repr, map(tuple, gold_rows)))


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in DEFAULTS:
        sys.exit(__doc__)
    dataset = sys.argv[1]
    runs = sys.argv[2:] or DEFAULTS[dataset]
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_eval import load_split
    from text2sql.evaluation.execution import execute, same_result

    examples = load_split(dataset, "dev")[0]
    gold: dict = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"{'run':62s} {'n':>5s} {'strict':>7s} {'perm':>7s} {'set':>7s}  check", flush=True)
    for name in runs:
        run = next((b / name for b in SEARCH if (b / name / "preds.json").exists()), None)
        if run is None:
            print(f"{name}: not found", flush=True)
            continue
        preds = json.loads((run / "preds.json").read_text())
        per_q: dict = {}
        for ex in examples:
            if ex.qid not in preds:
                continue
            if ex.qid not in gold:
                gold[ex.qid] = execute(ex.db_path, ex.gold_sql)
            g, p = gold[ex.qid], execute(ex.db_path, preds[ex.qid])
            if p.ok and g.ok:
                ordered = re.search(r"\border\s+by\b", ex.gold_sql, re.I) is not None
                strict = same_result(p, g, ex.gold_sql)
                perm = strict or perm_same(p.rows, g.rows, ordered)
                sett = strict or set_same(p.rows, g.rows)
            else:
                strict = perm = sett = False
            per_q[ex.qid] = [int(strict), int(perm), int(sett)]
        (CACHE / f"{dataset}-{name}.json").write_text(json.dumps(per_q))
        n = len(per_q)
        acc = [sum(v[i] for v in per_q.values()) / n for i in range(3)]
        check = ""
        mfile = run / "metrics.json"
        if mfile.exists():
            rep = json.loads(mfile.read_text()).get("execution_accuracy")
            check = "ok" if rep is not None and abs(rep - acc[0]) < 0.002 else f"strict differs from metrics.json ({100 * (rep or 0):.1f}%)"
        print(f"{name:62s} {n:5d} {100 * acc[0]:6.1f}% {100 * acc[1]:6.1f}% {100 * acc[2]:6.1f}%  {check}", flush=True)


if __name__ == "__main__":
    main()
