"""Paired comparison of runs on the same dev questions: exact McNemar test + paired 95% CI.

  python scripts/mcnemar.py                      built-in list of comparisons
  python scripts/mcnemar.py RUN_A RUN_B spider   one comparison (run folder names, dataset)

Per-question correctness is recomputed with the repo's own execute()/same_result(), so it matches
the EX in metrics.json (checked and printed for every run). Runs are looked up in runs/ and in
/scratch/$USER/his_runs/runs/. Correctness is cached in /scratch/$USER/correct_cache/.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_eval import load_split  # noqa: E402

from text2sql.evaluation.execution import execute, same_result  # noqa: E402

USER = os.environ.get("USER", "")
SEARCH = [ROOT / "runs", Path("/scratch") / USER / "his_runs" / "runs"]
CACHE = Path("/scratch") / USER / "correct_cache"

HIS_SP_LLM = "llm-spider-Qwen_Qwen2.5-Coder-7B-Instruct"
HIS_SP_PIPE = "pipeline-spider-Qwen_Qwen2.5-Coder-7B-Instruct"
HIS_BI_LLM = "llm-bird-Qwen_Qwen2.5-Coder-7B-Instruct"
HIS_BI_PIPE = "pipeline-bird-Qwen_Qwen2.5-Coder-7B-Instruct"

# (label, run A, run B, dataset); every line reports EX(A) - EX(B)
PAIRS = [
    ("SPIDER tuned vs untuned, single query", "np-v3-qlora-alone", HIS_SP_LLM, "spider"),
    ("SPIDER tuned vs untuned, full pipeline", "np-v3-qlora-full", HIS_SP_PIPE, "spider"),
    ("SPIDER tuned: full pipeline vs single query", "np-v3-qlora-full", "np-v3-qlora-alone", "spider"),
    ("SPIDER tuned: repair only vs single query", "ab-abl-qlora-spider-repair", "np-v3-qlora-alone", "spider"),
    ("SPIDER tuned: voting only vs single query", "ab-abl-qlora-spider-vote", "np-v3-qlora-alone", "spider"),
    ("SPIDER tuned: repair only vs full pipeline", "ab-abl-qlora-spider-repair", "np-v3-qlora-full", "spider"),
    ("SPIDER tuned: pruning off vs on", "ab-abl-qlora-spider-noprune", "np-v3-qlora-full", "spider"),
    ("SPIDER untuned: pipeline vs baseline", HIS_SP_PIPE, HIS_SP_LLM, "spider"),
    ("BIRD tuned: pruning off vs on", "ab-abl-qlora-bird-noprune", "v3-bird-qlora-full", "bird"),
    ("BIRD tuned no-prune pipeline vs untuned baseline", "ab-abl-qlora-bird-noprune", HIS_BI_LLM, "bird"),
    ("BIRD tuned vs untuned, pruned pipeline", "v3-bird-qlora-full", HIS_BI_PIPE, "bird"),
    ("BIRD untuned: pipeline vs baseline", HIS_BI_PIPE, HIS_BI_LLM, "bird"),
    ("BIRD tuned: full pipeline vs single query (pruned)", "v3-bird-qlora-full", "v3-bird-qlora-alone", "bird"),
]

_examples: dict[str, list] = {}
_gold: dict[str, object] = {}


def find_run(name: str) -> Path | None:
    for base in SEARCH:
        if (base / name / "preds.json").exists():
            return base / name
    return None


def examples_for(dataset: str) -> list:
    if dataset not in _examples:
        _examples[dataset] = load_split(dataset, "dev")[0]
    return _examples[dataset]


def correctness(name: str, dataset: str) -> dict[str, int] | None:
    """{qid: 0/1} for a run, or None if the run is not found. Cached on disk."""
    run = find_run(name)
    if run is None:
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE / f"{dataset}-{name}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    preds = json.loads((run / "preds.json").read_text())
    out: dict[str, int] = {}
    for ex in examples_for(dataset):
        if ex.qid not in preds:
            continue
        if ex.qid not in _gold:
            _gold[ex.qid] = execute(ex.db_path, ex.gold_sql)
        pred_res = execute(ex.db_path, preds[ex.qid])
        out[ex.qid] = int(same_result(pred_res, _gold[ex.qid], ex.gold_sql))
    cache_file.write_text(json.dumps(out))
    mfile = run / "metrics.json"
    if mfile.exists():
        reported = json.loads(mfile.read_text()).get("execution_accuracy")
        mine = sum(out.values()) / len(out)
        flag = "ok" if reported is not None and abs(reported - mine) < 0.002 else "MISMATCH"
        print(f"  [{flag}] {name}: recomputed EX {100 * mine:.2f}% vs metrics.json "
              f"{100 * (reported or 0):.2f}%", flush=True)
    return out


def exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_stats(ca: dict[str, int], cb: dict[str, int]) -> dict:
    qs = sorted(set(ca) & set(cb))
    n = len(qs)
    only_a = sum(1 for q in qs if ca[q] and not cb[q])
    only_b = sum(1 for q in qs if cb[q] and not ca[q])
    both = sum(1 for q in qs if ca[q] and cb[q])
    d = (only_a - only_b) / n
    se = math.sqrt(max((only_a + only_b) / n - d * d, 0.0) / n)
    return {"n": n, "ex_a": sum(ca[q] for q in qs) / n, "ex_b": sum(cb[q] for q in qs) / n,
            "diff": d, "lo": d - 1.96 * se, "hi": d + 1.96 * se,
            "only_a": only_a, "only_b": only_b, "both": both,
            "neither": n - both - only_a - only_b, "p": exact_p(only_a, only_b)}


def compare(label: str, a: str, b: str, dataset: str) -> None:
    ca, cb = correctness(a, dataset), correctness(b, dataset)
    if ca is None or cb is None:
        missing = a if ca is None else b
        print(f"{label}\n  skipped: run not found ({missing})\n")
        return
    s = paired_stats(ca, cb)
    verdict = "significant at 0.05" if s["p"] < 0.05 else "not significant"
    print(f"{label}\n  A={a}\n  B={b}\n"
          f"  EX A {100 * s['ex_a']:.1f}%  B {100 * s['ex_b']:.1f}%   A-B {100 * s['diff']:+.1f} pts "
          f"(95% CI {100 * s['lo']:+.1f} to {100 * s['hi']:+.1f}), n={s['n']}\n"
          f"  only A right {s['only_a']}, only B right {s['only_b']}, both {s['both']}, "
          f"neither {s['neither']}\n  exact McNemar p = {s['p']:.4f} ({verdict})\n", flush=True)


def main() -> None:
    if len(sys.argv) == 4:
        compare(f"{sys.argv[1]} vs {sys.argv[2]}", sys.argv[1], sys.argv[2], sys.argv[3])
        return
    for label, a, b, dataset in PAIRS:
        compare(label, a, b, dataset)


if __name__ == "__main__":
    main()
