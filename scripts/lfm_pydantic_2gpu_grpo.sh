#!/usr/bin/env bash
# ============================================================================
# lfm_pydantic_2gpu_grpo.sh — matched GRPO denominator for the P2 ES cell.
# LFM2.5-1.2B · pydantic-adherence · MATCHED to qwen grpo_pydantic_full recipe
# (gen16 / lr1e-4 / temp1.0 / rep1.0 / 500-train / save25) so the ES pop64+greedy
# numbers get a clean same-protocol GRPO denominator on the SAME held-out slice.
#
# Data comparability: --seed N moves ONLY the optimizer; the train draw is the
# SAME shuffle(data_seed=0)[0:500] diff-0 pool as ES and as qwen. Eval is greedy,
# --slice 500:600 --kl, base + every ckpt + final (paired, base re-scored).
#
# 3 seeds on 2 GPUs => 2 waves: {s0->GPU0, s1->GPU1} in parallel, then {s2->GPU0}.
#
# Usage (from repo root, or set REPO=/path):
#   bash scripts/lfm_pydantic_2gpu_grpo.sh              # seeds 0 1 2 (default)
#   bash scripts/lfm_pydantic_2gpu_grpo.sh 0 1          # just 0 and 1 (one wave)
#   bash scripts/lfm_pydantic_2gpu_grpo.sh 2            # just seed 2 (GPU0)
# Detached:
#   nohup bash scripts/lfm_pydantic_2gpu_grpo.sh > outputs/lfm_pydantic_p2/grpo_2gpu.driver.log 2>&1 &
# ============================================================================
set -u

REPO="${REPO:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "$REPO" || { echo "!! cannot cd to REPO=$REPO"; exit 1; }

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYDANTIC_DIFFICULTY_KEEP_FILE="${PYDANTIC_DIFFICULTY_KEEP_FILE:-outputs/pydantic_difficulty0_sha1.json}"

MODEL=lfm2.5-1.2b
ENV=env:primeintellect/pydantic-adherence
OUT=outputs/lfm_pydantic_p2
mkdir -p "$OUT"
MASTER="$OUT/grpo_2gpu.driver.log"

# Seeds to run (default all three). Any args override.
if [ "$#" -ge 1 ]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi

# ---------------------------------------------------------------- preflight ---
fail=0
[ -f run.py ] || { echo "!! run.py not found in $REPO"; fail=1; }
[ -f "$PYDANTIC_DIFFICULTY_KEEP_FILE" ] || { echo "!! diff-0 filter missing: $PYDANTIC_DIFFICULTY_KEEP_FILE"; fail=1; }
python -c "import email_validator" 2>/dev/null || { echo "!! python pkg 'email_validator' missing -> pip install email-validator"; fail=1; }
python -c "import sys,os; p=os.environ.get('PRIME_ENV_PYTHON') or '.venv-prime/bin/python'; sys.exit(0 if os.path.exists(p) else 1)" \
  || { echo "!! .venv-prime/bin/python missing -> scripts/setup_prime_venv.sh primeintellect/pydantic-adherence"; fail=1; }
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
[ "${NGPU:-0}" -ge 1 ] || { echo "!! no visible GPUs"; fail=1; }
[ "$fail" -eq 0 ] || { echo "== preflight FAILED, aborting =="; exit 1; }

log(){ echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$MASTER"; }

# ------------------------------------------------- one GRPO seed: train+eval --
run_grpo_seed(){  # $1=seed
  local S="$1"
  local RG="$OUT/grpo_lfm_pydantic_full_s${S}"
  local SLOG="$RG.log"
  local gpu="${CUDA_VISIBLE_DEVICES:-?}"
  log "gpu${gpu} s$S | ########## GRPO SEED $S START (gen16 lr1e-4 temp1.0 500smp save25) ##########"
  rm -rf "$RG"
  python run.py --config configs/grpo_pydantic_adherence.toml --seed "$S" --model "$MODEL" \
    --num-generations 16 --learning-rate 1e-4 \
    --per-device-train-batch-size 2 --gradient-accumulation-steps 8 \
    --temperature 1.0 --repetition-penalty 1.0 --save-steps 25 \
    --output-dir "$RG" > "$SLOG" 2>&1
  if [ ! -f "$RG/checkpoint-final/adapter_model.safetensors" ]; then
    log "gpu${gpu} s$S | !! GRPO TRAIN FAILED — tail:"; tail -20 "$SLOG" | tee -a "$MASTER"; return 1
  fi
  # held-out eval: base + every ckpt + final, paired --kl, SAME slice as ES/qwen
  local adap=(base)
  for c in $(ls -d "$RG"/checkpoint-* 2>/dev/null | grep -E 'checkpoint-[0-9]+$' | sort -t- -k2 -n); do adap+=("$c"); done
  [ -d "$RG/checkpoint-final" ] && adap+=("$RG/checkpoint-final")
  log "gpu${gpu} s$S | EVAL [${#adap[@]} adapters incl base] slice 500:600 --kl"
  python -m grpo_es.eval --task "$ENV" --model "$MODEL" --chat-template on --kl \
    --slice 500:600 --adapter "${adap[@]}" \
    --json "$RG/eval.json" --per-sample "$RG/persample.jsonl" >> "$SLOG" 2>&1 \
    && log "gpu${gpu} s$S | eval.json written OK" || log "gpu${gpu} s$S | !! EVAL FAILED"
  log "gpu${gpu} s$S | ########## GRPO SEED $S DONE ##########"
}

# ------------------------------------------------- schedule 2-at-a-time waves --
log "===== lfm pydantic GRPO 2gpu driver START (SEEDS='${SEEDS[*]}', ${NGPU} GPUs) ====="
nvidia-smi --query-gpu=index,memory.used,power.draw --format=csv,noheader | tee -a "$MASTER"

i=0
n=${#SEEDS[@]}
while [ "$i" -lt "$n" ]; do
  sA="${SEEDS[$i]}"; sB="${SEEDS[$((i+1))]:-}"
  ( export CUDA_VISIBLE_DEVICES=0; run_grpo_seed "$sA" ) &
  pA=$!
  pB=""
  if [ -n "$sB" ] && [ "${NGPU:-1}" -ge 2 ]; then
    ( export CUDA_VISIBLE_DEVICES=1; run_grpo_seed "$sB" ) &
    pB=$!
  elif [ -n "$sB" ]; then
    # only 1 GPU: run sB after sA on GPU0
    wait "$pA"
    ( export CUDA_VISIBLE_DEVICES=0; run_grpo_seed "$sB" ) & pB=$!
  fi
  wait "$pA"; [ -n "$pB" ] && wait "$pB"
  i=$((i+2))
done

log "===== lfm pydantic GRPO 2gpu driver ALL COMPLETE ====="
echo
echo "================= GRPO RESULTS SUMMARY ================="
for S in "${SEEDS[@]}"; do
  RG="$OUT/grpo_lfm_pydantic_full_s${S}"
  if [ -f "$RG/eval.json" ]; then
    echo "-- $RG/eval.json --"
    python -c "import json; d=json.load(open('$RG/eval.json')); r=d if isinstance(d,list) else d.get('results',d); print(json.dumps(r,indent=0)[:800])" 2>/dev/null \
      || echo "   (eval.json present; inspect manually)"
  else
    echo "-- $RG: NO eval.json (check $RG.log) --"
  fi
done
