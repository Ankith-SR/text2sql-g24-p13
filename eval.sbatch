#!/bin/bash
#SBATCH -J qlora-eval
#SBATCH -A class_cse57382398fall2026
#SBATCH -p public
#SBATCH -q class
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-03:00
#SBATCH --export=NONE
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err

ADAPTER=$1; LIMIT=$2; TAG=$3
ENV=$HOME/.conda/envs/t2s-vllm/bin
export HF_HOME=/scratch/$USER/hf
export PYTHONPATH=$HOME/text2sql-g24-p13/src
export VLLM_BASE_URL=http://localhost:8000/v1
cd $HOME/text2sql-g24-p13
[ -f .env ] || cp .env.example .env

$ENV/vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --enable-lora \
  --lora-modules qlora=$ADAPTER --max-lora-rank 16 --port 8000 &
SERVER_PID=$!
for i in $(seq 1 90); do curl -s localhost:8000/v1/models > /dev/null && break; sleep 10; done

PY=$ENV/python
$PY scripts/run_eval.py --system pipeline --config configs/pipeline_qlora.yaml --limit $LIMIT --name ${TAG}-qlora-full
$PY scripts/run_eval.py --system pipeline --config configs/pipeline_qlora.yaml --set n_candidates=1 max_repairs=0 --limit $LIMIT --name ${TAG}-qlora-alone
$PY scripts/run_eval.py --system pipeline --config configs/pipeline.yaml --model Qwen/Qwen2.5-Coder-7B-Instruct --set backend=vllm --limit $LIMIT --name ${TAG}-base-full
$PY scripts/run_eval.py --system pipeline --config configs/pipeline.yaml --model Qwen/Qwen2.5-Coder-7B-Instruct --set backend=vllm n_candidates=1 max_repairs=0 --limit $LIMIT --name ${TAG}-base-alone

kill $SERVER_PID
