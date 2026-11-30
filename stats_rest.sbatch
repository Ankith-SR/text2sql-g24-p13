#!/bin/bash
#SBATCH -J stats
#SBATCH -A class_cse57382398fall2026
#SBATCH -p public
#SBATCH -q class
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-02:00
#SBATCH --export=NONE
#SBATCH -o /scratch/%u/untuned_stats2.log
#SBATCH -e /scratch/%u/untuned_stats2.log
cd $HOME/text2sql-g24-p13
P=$HOME/.conda/envs/t2s-vllm/bin/python
$P scripts/mcnemar.py ab-abl-base-bird-alone llm-bird-Qwen_Qwen2.5-Coder-7B-Instruct bird
$P scripts/rescore_relaxed.py spider ab-abl-base-spider-alone ab-abl-base-spider-vote ab-abl-base-spider-repair ab-abl-base-spider-noprune
$P scripts/rescore_relaxed.py bird ab-abl-base-bird-alone ab-abl-base-bird-noprune
