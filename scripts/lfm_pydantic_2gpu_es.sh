#!/usr/bin/env bash
# ============================================================================
# LFM2.5-1.2B pydantic-adherence — ES, TWO SEEDS IN PARALLEL on 2x RTX 5090.
# P2 in PRIORITIES_1JUL.md: rerun the pydantic-LFM cell with the pop64+greedy
# WINNING recipe (not the old pop16/sampled) to close the recipe confound behind
# "LFM 36% vs Qwen 73%".
#
# Recipe (matches the qwen seeds12 run EXACTLY except member_batch 4->8, which is
# throughput-only and bit-identical under greedy fitness):
#   pop64 / greedy / lr1e-4 / trust1.0 / noise0.2 / eb16 / mb8
#   max_samples 500 / es_steps 44 / save_steps 4
# Every seed trains on the SAME shuffle(data_seed=0)[0:500] diff-0 pool (--seed
# moves ONLY the optimizer; data_seed is pinned in es.py) and evals on the SAME
# held-out slice 500:600 --kl -> directly comparable across seeds AND to qwen.
#
# Parallelism: seed A -> GPU 0, seed B -> GPU 1, launched together, ~2.4 h wall
# (vs ~4.8 h serial). trackio project = output-dir basename, so the two runs log
# to DISTINCT projects and never collide.
#
# Usage (run from the repo root, or set REPO=/path/to/repo):
#   bash scripts/lfm_pydantic_2gpu_es.sh            # seeds 0 and 1 (default)
#   bash scripts/lfm_pydantic_2gpu_es.sh 0 1        # explicit
#   bash scripts/lfm_pydantic_2gpu_es.sh 2 2 shuffle# seed 2 + seed-2 shuffle ctrl
# The optional 3rd arg "shuffle" makes GPU 1's run add --es-shuffle-fitness
# (movement-vs-selection control) and tags its output dir _shuf.
# ============================================================================
set -u

REPO="${REPO:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
cd "$REPO" || { echo "!! cannot cd to REPO=$REPO"; exit 1; }

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYDANTIC_DIFFICULTY_KEEP_FILE="${PYDANTIC_DIFFICULTY_KEEP_FILE:-outputs/pydantic_difficulty0_sha1.json}"

MODEL=lfm2.5-1.2b
ENV=env:primeintellect/pydantic-adherence
STEPS=44
SAVE=4
MB=8                       # member_batch: 8 fits ~18.5GB, feeds GPU 99%/480W
EB=16                      # eval_batch: MUST match qwen for comparability
POP=64
OUT=outputs/lfm_pydantic_p2
mkdir -p "$OUT"

SEED_A="${1:-0}"           # -> GPU 0
SEED_B="${2:-1}"           # -> GPU 1
SHUF="${3:-}"              # "shuffle" => GPU 1 run is the shuffle control

# ---------------------------------------------------------------- preflight ---
fail=0
[ -f run.py ] || { echo "!! run.py not found in $REPO"; fail=1; }
[ -f "$PYDANTIC_DIFFICULTY_KEEP_FILE" ] || { echo "!! diff-0 filter missing: $PYDANTIC_DIFFICULTY_KEEP_FILE"; fail=1; }
python -c "import email_validator" 2>/dev/null || { echo "!! python pkg 'email_validator' missing (pydantic reward will mis-score) -> pip install email-validator"; fail=1; }
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
[ "${NGPU:-0}" -ge 2 ] || { echo "!! need >=2 visible GPUs, saw ${NGPU:-0}"; fail=1; }
[ "$fail" -eq 0 ] || { echo "== preflight FAILED, aborting =="; exit 1; }

# ------------------------------------------- ES ckpt enumeration (resume) -----
all_global_ckpts(){  # $1 = base RE dir -> "globalstep<TAB>path" sorted
  local RE="$1"
  for d in "$RE" "$RE"__r*; do
    [ -d "$d" ] || continue
    local base=0
    [[ "$d" =~ __r([0-9]+)$ ]] && base="${BASH_REMATCH[1]}"
    for c in "$d"/checkpoint-*; do
      [ -f "$c/adapter_model.safetensors" ] || continue
      local b; b=$(basename "$c")
      [[ "$b" =~ ^checkpoint-([0-9]+)$ ]] || continue
      echo -e "$((base + BASH_REMATCH[1]))\t$c"
    done
  done | sort -n
}
es_has_final(){ for d in "$1" "$1"__r*; do [ -f "$d/checkpoint-final/adapter_model.safetensors" ] && return 0; done; return 1; }

# ---------------------------------------------------------------- one seed ----
# Runs entirely on whatever GPU the caller pinned via CUDA_VISIBLE_DEVICES.
run_es_seed(){  # $1=seed  $2=RE(outdir)  $3=extra_flags(optional, e.g. --es-shuffle-fitness)
  local S="$1" RE="$2" EXTRA="${3:-}"
  local DLOG="$RE.driver.log"
  log(){ echo "[$(date '+%F %H:%M:%S')] gpu${CUDA_VISIBLE_DEVICES:-?} s$S | $*" | tee -a "$DLOG"; }
  log "########## ES SEED $S START (pop$POP greedy eb$EB mb$MB, $STEPS steps) EXTRA='$EXTRA' ##########"
  rm -rf "$RE" "$RE"__r*

  es_train(){  # steps initpath outdir
    local st="$1" init="$2" outd="$3"
    local initflag=(); [ -n "$init" ] && initflag=(--es-init-adapter "$init")
    python run.py --config configs/es_pydantic_adherence.toml --seed "$S" --model "$MODEL" \
      --es-population "$POP" --es-greedy-fitness --es-lr 1e-4 --es-trust-ratio 1.0 --es-noise-ratio 0.2 \
      --es-eval-batch "$EB" --es-member-batch "$MB" \
      --max-samples 500 --es-steps "$st" --save-steps "$SAVE" \
      $EXTRA "${initflag[@]}" --output-dir "$outd" >> "$outd.log" 2>&1
  }

  es_train "$STEPS" "" "$RE"
  # crash-resume: relaunch remaining steps from the latest ckpt into a __r<gstep> segment
  local attempts=0
  while ! es_has_final "$RE" && [ "$attempts" -lt 8 ]; do
    attempts=$((attempts+1)); sleep 5
    local lc gstep path; lc=$(all_global_ckpts "$RE" | tail -1)
    gstep=$(echo "$lc" | cut -f1); path=$(echo "$lc" | cut -f2)
    if [ -z "$gstep" ]; then log "crash before any ckpt (attempt $attempts) -> cold restart"; rm -rf "$RE"; es_train "$STEPS" "" "$RE"; continue; fi
    local remaining=$((STEPS - gstep))
    [ "$remaining" -le 0 ] && { log "reached step $gstep w/o final -> use last ckpt as final"; break; }
    local SEG="${RE}__r${gstep}"; rm -rf "$SEG"
    log "RESUME attempt $attempts from gstep $gstep; $remaining steps left -> $SEG"
    es_train "$remaining" "$path" "$SEG"
  done

  # ---- held-out eval: base + every ckpt (all segments) + final, paired --kl ----
  local adap=(base) fin=""
  while read -r g p; do [ -n "$p" ] && adap+=("$p"); done < <(all_global_ckpts "$RE")
  for d in "$RE"__r* "$RE"; do [ -f "$d/checkpoint-final/adapter_model.safetensors" ] && fin="$d/checkpoint-final"; done
  [ -n "$fin" ] && adap+=("$fin")
  log "FINAL --kl EVAL [${#adap[@]} adapters incl base] slice 500:600"
  python -m grpo_es.eval --task "$ENV" --model "$MODEL" --chat-template on --kl \
    --slice 500:600 --adapter "${adap[@]}" \
    --json "$RE/eval.json" --per-sample "$RE/persample.jsonl" >> "$DLOG" 2>&1 \
    && log "eval.json written OK" || log "!! EVAL FAILED"
  log "########## ES SEED $S DONE ##########"
}

# ---------------------------------------------------------------- launch ------
RE_A="$OUT/es_lfm_pydantic_full_s${SEED_A}"
if [ "$SHUF" = shuffle ]; then
  RE_B="$OUT/es_lfm_pydantic_full_s${SEED_B}_shuf"; EXTRA_B="--es-shuffle-fitness"
else
  RE_B="$OUT/es_lfm_pydantic_full_s${SEED_B}";      EXTRA_B=""
fi

echo "===== LFM pydantic 2-GPU ES START $(date '+%F %H:%M:%S') ====="
echo "  GPU 0 <- seed $SEED_A  -> $RE_A"
echo "  GPU 1 <- seed $SEED_B  -> $RE_B ${EXTRA_B:+($EXTRA_B)}"
nvidia-smi --query-gpu=index,name,memory.used,power.draw --format=csv,noheader

( export CUDA_VISIBLE_DEVICES=0; run_es_seed "$SEED_A" "$RE_A" "" ) &
PID_A=$!
( export CUDA_VISIBLE_DEVICES=1; run_es_seed "$SEED_B" "$RE_B" "$EXTRA_B" ) &
PID_B=$!

echo "  launched: GPU0 pid=$PID_A  GPU1 pid=$PID_B  (tail -f $RE_A.driver.log $RE_B.driver.log)"
wait "$PID_A"; RC_A=$?
wait "$PID_B"; RC_B=$?

echo "===== LFM pydantic 2-GPU ES COMPLETE $(date '+%F %H:%M:%S') (rc: gpu0=$RC_A gpu1=$RC_B) ====="
for RE in "$RE_A" "$RE_B"; do
  if [ -f "$RE/eval.json" ]; then
    echo "-- $RE/eval.json --"
    python -c "import json,sys; d=json.load(open('$RE/eval.json')); r=d if isinstance(d,list) else d.get('results',d); print(json.dumps(r,indent=0)[:800])" 2>/dev/null \
      || echo "   (eval.json present; inspect manually)"
  else
    echo "-- $RE: NO eval.json (check $RE.driver.log) --"
  fi
done
