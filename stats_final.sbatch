#!/bin/bash
#SBATCH -J stats2
#SBATCH -A class_cse57382398fall2026
#SBATCH -p public
#SBATCH -q class
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-03:00
#SBATCH --export=NONE
#SBATCH -o /scratch/%u/bird_extra_stats.log
#SBATCH -e /scratch/%u/bird_extra_stats.log
cd $HOME/text2sql-g24-p13
P=$HOME/.conda/envs/t2s-vllm/bin/python
r() { ls -d runs/*-abl-$1-bird-$2 2>/dev/null | head -1 | xargs -r basename; }
pair() { if [ -n "$1" ] && [ -n "$2" ] && [ -f runs/$1/preds.json ] && [ -f runs/$2/preds.json ]; then $P scripts/mcnemar.py $1 $2 bird; else echo "SKIP (run missing): $1 vs $2"; fi; }
UA=$(r base noprune-alone); UR=$(r base noprune-repair); UV=$(r base noprune-vote); UF=$(r base noprune); UVAL=$(r base values)
QA=$(r qlora noprune-alone); QR=$(r qlora noprune-repair); QV=$(r qlora noprune-vote); QF=$(r qlora noprune); QVAL=$(r qlora values)
echo "runs: UA=$UA UR=$UR UV=$UV UF=$UF UVAL=$UVAL | QA=$QA QR=$QR QV=$QV QF=$QF QVAL=$QVAL"
pair "$UV" "$UA"; pair "$UR" "$UA"; pair "$UF" "$UA"; pair "$UF" "$UV"; pair "$UF" "$UR"
pair "$QV" "$QA"; pair "$QR" "$QA"; pair "$QF" "$QA"; pair "$QF" "$QV"; pair "$QF" "$QR"
pair "$QA" "$UA"; pair "$QR" "$UR"; pair "$QV" "$UV"
pair "$UVAL" "$UF"
RUNS=""; for x in $UA $UR $UV $QA $QR $QV $UVAL $QVAL; do [ -f runs/$x/preds.json ] && RUNS="$RUNS $x"; done
[ -n "$RUNS" ] && $P scripts/rescore_relaxed.py bird $RUNS
echo DONE
