#!/bin/bash
#SBATCH -J qlora-v2-pilot
#SBATCH -A class_cse57382398fall2026
#SBATCH -p public
#SBATCH -q class
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-00:30
#SBATCH --export=NONE
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err

PY=$HOME/.conda/envs/t2s-train/bin/python
export HF_HOME=/scratch/$USER/hf
export PYTHONPATH=$HOME/text2sql-g24-p13/src
cd $HOME/text2sql-g24-p13

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -m text2sql.training.qlora_sft --config configs/qlora_v2.yaml --pilot 500
