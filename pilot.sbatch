#!/bin/bash
#SBATCH -J qlora-pilot
#SBATCH -A class_cse57382398fall2026
#SBATCH -p public
#SBATCH -q class
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-01:00
#SBATCH --export=NONE
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err

PY=$HOME/.conda/envs/t2s-train/bin/python
export HF_HOME=/scratch/$USER/hf
export PYTHONPATH=$HOME/text2sql-g24-p13/src
cd $HOME/text2sql-g24-p13

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import yaml, torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"
$PY -m text2sql.training.qlora_sft --config configs/qlora.yaml --pilot 500
