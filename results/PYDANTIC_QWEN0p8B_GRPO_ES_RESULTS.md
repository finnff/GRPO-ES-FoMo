# Pydantic-adherence (Qwen3.5-0.8B): GRPO vs ES — ES recovers 73% (the model×task crossover)

**Result:** on `pydantic-adherence`/qwen3.5-0.8b, tuned-greedy ES reaches **73% of GRPO's held-out
reward gain at the pre-registered peak (79% at final)** — GRPO clearly wins this cell, but ES recovers
**far more here than it does on the *same task* with LFM-1.2B (36%)**. That is the load-bearing
**model × task crossover**: LFM is strong@countdown / weak@pydantic, Qwen is the reverse. Both methods
are decisive per-seed (ES seed-t=148, GRPO seed-t=42), the ES gain is astonishingly tight across seeds
(±0.004 at the peak), and the single-seed 73% from the seed-0 pilot **reproduces exactly at 3 seeds**.
Validated with **3 seeds** on a single FIXED held-out window (`data_seed` pinned ⇒ same 100 eval
prompts across seeds, per-sample-aligned) **+ a shuffle control** (2026-07-03) proving the gain is
**selection, not movement** (edge **+0.370, t=8.44**; movement-only null negative). All runs logged to
**trackio** (`finnff/trackio`).

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen3.5-0.8B` (LoRA: r=16, α=32, dropout=0.05, targets q/k/v/out_proj; adapter ‖θ₀‖=11.31) |
| Task | `env:primeintellect/pydantic-adherence` (emit JSON validating against a per-sample Pydantic schema) |
| Reward | graded rubric = fraction of model fields that validate (`grpo_es/rewards/pydantic_graded.py`); dense, not the env's binary |
| Difficulty filter | difficulty-0 rows only (`PYDANTIC_DIFFICULTY_KEEP_FILE=outputs/pydantic_difficulty0_sha1.json`, 1336 of 1971), AND schema-loadable (row_filter drops 656/1971 unwinnable rows) |
| Train data | `shuffle(data_seed=0)[0:500]` (`max_samples=500`) — same 500-row pool for all seeds/arms (`--seed` moves only the optimizer/sampling; `data_seed` pinned in `es.py:505` / `grpo.py:104`) |
| Held-out | `--slice 500:600` = 100 prompts, disjoint from train (500 ≥ 500), FIXED across all seeds |
| Base anchor | reward **0.2717**, exact-match **0.020**, mean len **1196** tok, clip 7% (same slice) |
| Decode (eval) | greedy, chat_template on (thinking auto-off via the 0.8B template's `enable_thinking=False`), max_new 1024; base re-scored in-call with `--kl` → every Δ is paired |
| Seeds | 0, 1, 2 |
| Hardware | 1× RTX 5090 (32 GB); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, env `FoMo-RL` |

## Qwen-specific decode note

Qwen3.5-0.8B is **verbose** on pydantic: the base greedy completion runs to the 1024 cap ~7% of the
time (mean len 1196 with clipping ⇒ answers get truncated). This is why the qwen-pydantic cell needs
`max_completion_length=1024` (the LFM-tuned 512 cap **starved** verbose Qwen — see
`qwen0p8b-countdown-cap-and-thinking`). Both arms then **shorten** the output as they learn to emit
tight valid JSON (ES → ~650–880 tok, GRPO → ~250–400 tok; see the signature table). Thinking is
already off by default on the 0.8B template, so no `enable_thinking` override is needed.

## Hyperparameters

| | **GRPO** | **ES** |
|---|---|---|
| LR | 1e-4 | es_lr 1e-4 |
| KL / trust | β = 0.02 | trust_ratio 1.0 → cap = ‖θ₀‖ = 11.31 |
| Noise | — | noise_ratio 0.2 → σ = 2.18e-3, step-noise-norm 2.26 |
| Fitness | (sampled groups) | **greedy-fitness** (scores greedy rollouts) |
| Batch | num_gen 16, per-device 2, grad-accum 8, temp 1.0, rep 1.0 | population 64×2 (antithetic), eval_batch 16, member_batch 4 |
| Steps | 500 samples → **500** optimizer steps (save 25) | **44** ES steps (save 4) |
| Lengths | max_completion 1024, chat_template on | (same) |

## Best so far  ✅ 3-SEED CONFIRMED — ES recovers 73% @peak / 79% @final

**Authoritative = 3 seeds, each n=100 held-out** ([500:600], greedy, paired, base re-scored in-call).
Pre-registered checkpoints are the **seed-0 pooled argmax** (GRPO=ckpt-325, ES=global-step-36), applied
to all seeds (not per-seed argmax → no selection bias). Δ = vs base reward 0.2717.

| arm | config | seed 0 | seed 1 | seed 2 | **3-seed mean** | status |
|---|---|---|---|---|---|---|
| **GRPO** | gen16, lr1e-4, temp1.0, ckpt-325 | +0.4848 | +0.4982 | +0.4593 | **+0.4808 ± 0.0198** | ✅ SOLID |
| **ES** | pop64·eb16, **greedy-fitness, lr1e-4**, step-36 | +0.3529 | +0.3556 | +0.3475 | **+0.3520 ± 0.0041** | ✅ SOLID |

**Both methods are decisive per-seed** (seed-level one-sample t vs 0, df=2): ES @peak +0.3520
**t=147.6, p<0.001** (sd 0.0041 — remarkably tight); GRPO @peak +0.4808 **t=42.1, p=0.001**. The gap is
**real, not parity** (this is the "ES trails" side of the thesis): seed-level paired GRPO−ES @peak
**+0.1288 (t=14.26, p=0.005)** ⇒ **ES recovery = 73%**. At the natural **final** checkpoint ES closes
some of the gap (ES +0.3673 ± 0.0273, GRPO +0.4649 ± 0.0130, gap +0.0975 t=8.35 p=0.014) ⇒ **79%**.

**GRPO wins exact-match by ~2×.** Against base exact 0.020:

| arm | Δexact @ pre-registered | Δexact @ final |
|---|---|---|
| GRPO | **+0.463** (s0 +0.430 / s1 +0.490 / s2 +0.470) | **+0.470** (s0 +0.460 / s1 +0.480 / s2 +0.470) |
| ES | +0.247 (s0 +0.250 / s1 +0.240 / s2 +0.250) | +0.243 (s0 +0.210 / s1 +0.240 / s2 +0.280) |

On this **parse/threshold** reward ES captures ~¾ of the *graded* reward gain but only ~½ of GRPO's
*exact-match* lift — the same qualitative pattern as the LFM-pydantic cell, and the opposite of the
dense-reward cells (countdown/alphabet), where ES *exceeds* GRPO on exact-match.

**Headline — this is the crossover cell.** Qwen recovers 73% where LFM recovers 36% **on the identical
task**, while on countdown the ordering flips (LFM ~100%, Qwen 24%):

| cell | ES recovery of GRPO | reward type |
|---|---|---|
| countdown (lfm1.2b) | ~100% | dense closeness |
| alphabet-sort (lfm1.2b) | 96% | dense sort-correctness |
| alphabet-sort (qwen0.8b) | 97–107% | dense sort-correctness |
| **Qwen-pydantic (0.8b)** | **73% / 79%** | parse/coherence threshold |
| LFM-pydantic (1.2b) | 36% | parse/coherence threshold |
| Qwen-countdown (0.8b) | 24% | dense (verbose-clip starved) |

**Thesis: ES matches GRPO on dense off-floor rewards, trails on threshold/parse rewards** — and *how
far* it trails is model-dependent (Qwen 73% ≫ LFM 36% on pydantic), which is the crossover the poster
needs error bars on. Now delivered: this cell is 3-seed.

## 3-seed reproducibility (n=100 held-out each; Δ vs base 0.2717)

| seed | GRPO ckpt-325 Δ | ES step-36 Δ | GRPO−ES @peak | GRPO final Δ | ES final Δ | GRPO−ES @final |
|---|---|---|---|---|---|---|
| 0 | +0.4848 | +0.3529 | +0.1319 | +0.4577 | +0.3371 | +0.1206 |
| 1 | +0.4982 | +0.3556 | +0.1426 | +0.4799 | +0.3903 | +0.0896 |
| 2 | +0.4593 | +0.3475 | +0.1118 | +0.4570 | +0.3745 | +0.0825 |
| **mean** | **+0.4808 ± 0.0198** | **+0.3520 ± 0.0041** | **+0.1288 (t=14.26, p=.005)** | **+0.4649 ± 0.0130** | **+0.3673 ± 0.0273** | **+0.0975 (t=8.35, p=.014)** |

Both arms reproduce across 3 seeds — neither is a single-seed fluke, and the seed-0 pilot's 73% is
exactly recovered. ES seed variance is **5× tighter than GRPO's** at the peak (±0.0041 vs ±0.0198).

## Held-out curves (n=100, greedy)

**ES** climbs monotonically and holds — no erosion (s0 peaks step-36 +0.353 then settles ~+0.34; s1
climbs to +0.399 @step-40/+0.390 final; s2 to +0.356 @step-40/+0.375 final). Peak location wanders
between step-36 and final across seeds = checkpoint-selection noise around a stable ~+0.35–0.39 level.
**GRPO** climbs fast to a ~+0.46–0.50 plateau by step ~100 and holds through step 500 (no erosion;
per-seed peaks at ckpt-325/175/125 — the pre-reg ckpt-325 is a fair mid-plateau pick).

## Metric signature — GRPO makes a larger, exact-match-buying move; ES stays conservative

| arm | KL to base (peak) | mean len (base 1196) | clip | Δexact |
|---|---|---|---|---|
| base | — | 1196 | 7% | — |
| **ES** | **~0.008–0.012** | ~650–880 | 1–3% | +0.24 |
| **GRPO** | **~0.034–0.056** | ~250–400 | 0% | +0.47 |

GRPO moves KL **~5× farther** than ES and **compresses length ~4×** (1196→~250), which is what buys the
extra exact-match. ES makes a **small-KL, half-length** move that captures most of the *graded* reward
(73–79%) but leaves ~half of GRPO's exact-match on the table. Both are clean policy moves (ES clip ≤3%,
GRPO clip 0% — no reward-hacking / token-spam basin at these settings).

## Efficiency — here ES is the LONG POLE (opposite of alphabet)

| arm | train wall-clock (per seed) | note |
|---|---|---|
| ES | **~9.7 h** | 44 steps × 128 members × 16 eval-prompts × **1024-token** greedy rollouts = huge per-step generation load |
| GRPO | **~1.7 h** | 500 steps × gen16 |

Unlike the alphabet cell (73-token rollouts ⇒ ES *faster* than GRPO), pydantic's **1024-token
completion cap × 128-member population × eb16** makes ES the compute-heavy leg here (GPU 98–99% /
~410–487 W throughout — fully saturated, just doing far more generation). Driver total for both seeds ×
both methods ≈ **22h 45m**, no crashes (clean single-segment runs, `seeds12_driver.sh` resume path
unused).

## Shuffle control (selection vs movement) — added 2026-07-03, PASSES decisively

`--es-shuffle-fitness` permutes the per-pair antithetic advantages across noise vectors ⇒ **same
trust-capped step magnitude, random direction, no fitness selection**. A cheap **pop-16** null was
trained to the real run's peak θ_dev (real ckpt-36 = **8.2**), and base + real ckpt-36 + the θ-matched
null were scored in **one joint eval** on the **pinned headline slice** (`PYDANTIC_DIFFICULTY_KEEP_FILE`
set ⇒ base **0.2717**, identical 100 prompts as the 3-seed results; real ckpt-36 reproduces **+0.3529**,
exactly the seed-0 headline). Per-prompt paired edge = real − null:

| null ckpt | θ_dev | null Δ (movement-only) | edge = real − null (paired) |
|---|---|---|---|
| checkpoint-7 | 7.69 | −0.068 | +0.421 (t=9.64, p=7e-16) |
| **checkpoint-8** | **8.08** (≈real peak 8.2) | **−0.017** | **+0.370 (t=8.44, p=3e-13)** |
| checkpoint-9 | 8.71 | −0.015 | +0.368 (t=8.75, p=6e-14) |

**The entire +0.353 gain is selection.** Movement alone (θ-matched, random direction) is **negative to
flat** across the whole θ_dev sweep (−0.068 → −0.015). The **selection edge = +0.370 (t=8.44)** is the
**largest of the six cells** (pydantic-LFM +0.148 / alphabet-LFM +0.100 / alphabet-Qwen +0.172 /
countdown-LFM +0.138 / countdown-Qwen +0.065 ns) — simply because this cell's real gain is the largest.
Robust to slice: the edge is **+0.402 (t=9.65)** re-evaluated on the unpinned fuller winnable set
(base 0.2215). Method note: the pop-16 null is a validated cheap proxy for a pop-64 null (calibrated
against the pydantic-LFM pop-64 edge); nulls are ~pop-invariant because they are random-direction steps
at the trust-capped magnitude.

**Movement-magnitude check.** The null reaches θ_dev 7.7–8.7 (spanning and exceeding the real peak 8.2)
yet delivers **negative** held-out — more movement, no benefit. It is *which direction* ES steps,
chosen by greedy fitness ranking, that produces the effect. Artifacts:
`outputs/qwen_pydantic_sweep/es_pydantic_eb16_full_s0_shuf_pop16/` (train + history w/ θ_dev),
joint eval `scratchpad/pydantic_keepfile_eval.sh` → `keepfile_pydantic_persample.jsonl`, edge
`scratchpad/joint_edge.py`.

## Open items / caveats

1. **Shuffle (movement-vs-selection) control — DONE (2026-07-03), passes decisively.** See the section
   above. Edge **+0.370 (t=8.44, p=3e-13, n=100)** on the pinned headline slice; movement-only null is
   **negative** across the whole θ_dev sweep. The gain is selection, not same-magnitude drift — same
   kill-shot as the sister cells (this cell's edge is the *largest* of the six because its real gain is
   the largest). Cheap pop-16 θ-matched null; result robust to slice (+0.402 on the unpinned winnable
   set). This resolves gap #7 for this cell.
2. **The LFM-36% vs Qwen-73% comparison still has a recipe confound.** The LFM-pydantic 36% cell was
   run with **pop16 + sampled fitness**; this Qwen cell uses **pop64 + greedy-fitness**. So "Qwen 73%
   > LFM 36% on the same task" mixes *model* and *ES recipe*. Resolving it (rerun LFM-pydantic with the
   pop64/greedy winning recipe, 3 seeds) is the ⭐ top priority in `PRIORITIES_1JUL.md` — until then the
   crossover is **partly** model, partly recipe. (The *within-model* Qwen story — pydantic 73% vs
   countdown 24%, same fixed recipe — is clean and unconfounded.)

## Configs & artifacts

- **GRPO:** `configs/grpo_pydantic_adherence.toml` + CLI overrides (`--num-generations 16
  --learning-rate 1e-4 --per-device-train-batch-size 2 --gradient-accumulation-steps 8 --temperature
  1.0 --repetition-penalty 1.0 --save-steps 25`, `use_trackio=true`)
- **ES:** `configs/es_pydantic_adherence.toml` + CLI overrides (`--es-population 64 --es-greedy-fitness
  --es-lr 1e-4 --es-trust-ratio 1.0 --es-noise-ratio 0.2 --es-eval-batch 16 --es-member-batch 4
  --max-samples 500 --es-steps 44 --save-steps 4`, `use_trackio=true`)
- **Driver:** `outputs/qwen_pydantic_sweep/seeds12_driver.sh` (seeds 1–2, ES→GRPO per seed, ES
  crash-resume via `__rN` segments — unused, runs were clean); seed-0 from the earlier pilot
- **Evals:** `outputs/qwen_pydantic_sweep/{es_pydantic_eb16_full,grpo_pydantic_full}_s{0,1,2}/eval.json`
  (+ `persample.jsonl`); aggregation `scratchpad/qwen_pydantic_agg.py`
- **Trackio:** all runs pushed to `finnff/trackio` (projects `es_pydantic_eb16_full_s{0,1,2}`,
  `grpo_pydantic_full_s{0,1,2}`; metrics synced to the finnff HF bucket, project name = output-dir basename)
- **Reproduce (one seed):** `PYDANTIC_DIFFICULTY_KEEP_FILE=outputs/pydantic_difficulty0_sha1.json
  python run.py --config configs/es_pydantic_adherence.toml --seed 0 --model qwen3.5-0.8b
  --es-population 64 --es-greedy-fitness --es-lr 1e-4 --es-trust-ratio 1.0 --es-noise-ratio 0.2
  --es-eval-batch 16 --es-member-batch 4 --max-samples 500 --es-steps 44 --save-steps 4
  --output-dir outputs/qwen_pydantic_sweep/es_pydantic_eb16_full_s0`

_Caveat: `es_lr` was not per-cell re-tuned (countdown-winner recipe transplanted). This is the "ES
trails GRPO" side of the thesis — the gap is genuine and significant per-seed; the value is that ES
recovers a *large, tight, reproducible* 73–79% here vs only 36% on LFM, which is the crossover evidence._
