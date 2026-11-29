#!/bin/bash
#SBATCH -J ablate
#SBATCH -A class_cse57382398fall2026
#SBATCH -p public
#SBATCH -q class
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH --export=NONE
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err

# sbatch ablate.sbatch ADAPTER MODEL DATASET TAG
#   MODEL   = base | qlora      DATASET = spider | bird
#   ADAPTER is only used for qlora; pass - for base
#   optional 5th argument: values (BIRD value retrieval, first 500 questions) or extra (BIRD no-pruning ladder)

# --- paths: another account edits only these four lines ---
REPO=$HOME/text2sql-g24-p13
VLLM=$HOME/.conda/envs/t2s-vllm/bin/vllm
PY=$HOME/.conda/envs/t2s-vllm/bin/python
HF=/scratch/$USER/hf
# -----------------------------------------------------------

ADAPTER=$1; M=$2; D=$3; TAG=$4
export HF_HOME=$HF
export PYTHONPATH=$REPO/src
PORT=$((10000 + SLURM_JOB_ID % 50000))
export VLLM_BASE_URL=http://localhost:$PORT/v1
cd $REPO
[ -f .env ] || cp .env.example .env

if [ "$D" = bird ]; then LIMIT=1534; else LIMIT=1034; fi
if [ "$M" = qlora ]; then
  CFG=configs/pipeline_qlora.yaml; NOPRUNE=configs/pipeline_qlora_noprune.yaml
  MODEL_ARGS=""; BE=""
  LORA_ARGS="--enable-lora --lora-modules qlora=$ADAPTER --max-lora-rank 16"
else
  CFG=configs/pipeline.yaml; NOPRUNE=configs/pipeline_noprune.yaml
  MODEL_ARGS="--model Qwen/Qwen2.5-Coder-7B-Instruct"; BE="backend=vllm"
  LORA_ARGS=""
fi
[ -f "$NOPRUNE" ] || { echo "missing $NOPRUNE"; exit 1; }

$VLLM serve Qwen/Qwen2.5-Coder-7B-Instruct $LORA_ARGS --max-model-len 16384 --port $PORT &
SERVER_PID=$!
for i in $(seq 1 90); do kill -0 $SERVER_PID 2>/dev/null || { echo "vLLM exited early"; exit 1; }; curl -s localhost:$PORT/v1/models > /dev/null && break; sleep 10; done
curl -s localhost:$PORT/v1/models > /dev/null || { echo "vLLM did not start"; kill $SERVER_PID; exit 1; }

run() {  # run NAME CONFIG [key=value ...]
  local name=$1 cfg=$2; shift 2
  $PY scripts/run_eval.py --system pipeline --config $cfg $MODEL_ARGS \
    --set $BE dataset=$D shots=0 "$@" --limit $LIMIT --name ${TAG}-abl-${M}-${D}-${name}
}

if [ "${5:-}" = values ]; then
  LIMIT=500
  run values $NOPRUNE values=true
  kill $SERVER_PID
  exit 0
fi

if [ "${5:-}" = extra ]; then
  # BIRD no-pruning ladder (single query, repair only, voting only), for the model chosen in $2
  [ "$D" = bird ] || { echo "extra mode is for bird"; kill $SERVER_PID; exit 1; }
  run noprune-alone  $NOPRUNE n_candidates=1 max_repairs=0
  run noprune-repair $NOPRUNE n_candidates=1 max_repairs=2
  run noprune-vote   $NOPRUNE n_candidates=5 max_repairs=0
  kill $SERVER_PID
  exit 0
fi

if [ "$D" = spider ]; then
  run vote    $CFG     n_candidates=5 max_repairs=0
  run repair  $CFG     n_candidates=1 max_repairs=2
  run noprune $NOPRUNE
  # the single-query endpoint through the pipeline code; the tuned side already has it (v3-alone)
  if [ "$M" = base ]; then run alone $CFG n_candidates=1 max_repairs=0; fi
else
  run noprune $NOPRUNE
  if [ "$M" = base ]; then run alone $CFG n_candidates=1 max_repairs=0; fi
fi

if [ "$D" = spider ] && [ "$M" = qlora ]; then
  run n3  $CFG n_candidates=3  max_repairs=2
  run n10 $CFG n_candidates=10 max_repairs=2
  run r1  $CFG n_candidates=5  max_repairs=1
fi

kill $SERVER_PID
