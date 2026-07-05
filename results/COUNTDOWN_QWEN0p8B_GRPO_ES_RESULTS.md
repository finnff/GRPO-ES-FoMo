# Countdown (Qwen3.5-0.8B): GRPO vs ES — ES recovers only 16–24% (the dense-but-starved cell)

**Seed-0, preliminary.** This is the low-recovery countdown cell: a *dense* closeness reward on which
ES nevertheless trails GRPO badly (16–24%), because the 0.8B model is verbose and the completions clip
against the 1024-token cap (77–82% clip), starving the reward signal. It is the within-model foil to
Qwen-pydantic (73%): same model, opposite outcome, so "dense reward ⇒ ES parity" is **not** a law.
A `--es-shuffle-fitness` selection-vs-movement control was added 2026-07-03 (see below).

## Setup

| | value |
|---|---|
| Model | `Qwen/Qwen3.5-0.8B` (thinking off by template default) |
| Task | `countdown` (local plain port: solvable targets, dense closeness reward, no tags) |
| Held-out | slice `0:100`, greedy decode, per-prompt paired, base re-scored in-call |
| Base | reward **0.1697**, exact **0.12**, mean_len ~1925, clip **77%** (cap 1024 starves this verbose model) |
| Decode cap | `max_completion_length = 1024` (the LFM-tuned 512 cap clipped ~97% → base frozen; 1024 lifts base 0.106→0.170) |

## Base-headroom across all 4 screening models (countdown)

The base-headroom grid (report Appendix B) screened alphabet/ascii/pydantic/reverse on all four
candidate models, but listed **countdown only in prose** ("base 0.355 LFM / 0.170 Qwen") because it is
a local port, not a Prime env. The full 4-model countdown row (generated 2026-07-05; greedy,
`eval_seed 999`, `--slice 0:100`, n=100, chat-template on, base re-scored in-call) closes that gap:

| Model | reward | exact | mean_len | clip | cap | headroom verdict |
|---|---|---|---|---|---|---|
| LFM-350M | 0.068 | 0.03 | 37 | 0% | 512 | **floored** — emits ~37-tok non-answers → kills both optimizers |
| LFM-1.2B | 0.355 | 0.27 | 1088 | 65% | 512 | off-floor, below ceiling → selected (sister cell) |
| **Qwen-0.8B** | **0.170** | **0.12** | 1925 | 77% | 1024 | off-floor but clip-starved → **selected (this cell)** |
| Qwen-2B | 0.428 | 0.33 | 1854 | 60% | 1024 | best headroom of the four → never trained (GPU budget) |

Grid-format row (matches Appendix B `rew / .exact`): `countdown  0.07/.03  0.35/.27  0.17/.12  0.43/.33`.

- **Cap is matched within family, not across the row:** LFM cells use the 512 cap, Qwen cells the 1024
  cap. Qwen is verbose (mean_len ~1.9k) and the 512 cap clips ~97% of its completions, freezing the
  Qwen-0.8B base at 0.106 (1024 lifts it to 0.170). Reporting each family at its own paper cap is the
  same protocol used for the two *trained* countdown cells.
- **The row reproduces the grid's selection logic:** the two trained countdown cells are exactly the two
  that sit off-floor-but-below-ceiling (LFM-1.2B 0.355, Qwen-0.8B 0.170); LFM-350M is floored (like its
  ascii 0.02/.00) and Qwen-2B has the most headroom of the four (like its alphabet 0.65 / pydantic 0.66)
  but was never trained. Note Qwen-2B at 0.428 clips only 60% (vs 0.8B's 77%) — the bigger model is both
  more capable and more concise on this task.
- Artifacts: `outputs/base_eval_grid/countdown/{lfm350m,lfm1.2b_validate,qwen2b}.json` (+`.persample.jsonl`);
  this cell's base from `outputs/qwen_countdown_sweep/base_probe_1024.json`. The LFM-1.2B re-run
  reproduced its pinned base exactly (0.3546 / 0.270), validating the protocol.

## Best so far (seed 0)

Pre-registered checkpoints: GRPO = final (ckpt-512), ES = post-hoc peak (ckpt-33) and pre-registered
final. Δ = vs base reward 0.1697.

| arm | config | ckpt | Δ reward | Δ exact |
|---|---|---|---|---|
| **GRPO** | lr1e-4, gen16, cap1024, temp1.0, 512 steps | 512 (=final) | **+0.1521** (→0.3218) | +0.12 (→0.24) |
| **ES** | v3 recipe: pop64·eb16·mb16, greedy-fitness, lr1e-4, cap1024, 44 steps | 33 (peak) | **+0.0374** (→0.2072) | +0.03 (→0.15) |
| ES | (same) | final (44) | +0.0239 (→0.1936) | +0.02 (→0.14) |

**ES recovery = +0.0374 / +0.1521 = 24% @peak, +0.0239 / +0.1521 = 16% @final.**

ES climbs late and shallow: ckpt-11 **−0.035**, ckpt-22 **−0.029**, ckpt-33 **+0.037** (peak), final
**+0.024**. It never gets clearly off the floor. GRPO climbs unevenly to +0.152 by step 512 (with a
mid-run dip at 256). Exact-match: GRPO wins ~1.6× (→.24 vs →.15) — the same optimizer fingerprint as the
other low-recovery cells (GRPO's larger move buys disproportionately more exact-match).

## Shuffle control (selection vs movement) — added 2026-07-03

`--es-shuffle-fitness` permutes the per-pair antithetic advantages across noise vectors: **same step
magnitude (trust-region capped), random direction, no fitness selection**. A pop-16 null was trained to
the real run's peak θ_dev (real ckpt-33 = **7.135**), and base + real ckpt-33 + θ-matched null were
evaluated in **one joint eval** (identical 100 prompts, same decode-from cap → clean per-prompt pairing).

| null ckpt | θ_dev | null Δ (movement-only) | edge = real − null (paired) |
|---|---|---|---|
| checkpoint-8 | 6.41 | **−0.040** | +0.078 (t=1.72, p=.09) |
| checkpoint-9 | 6.88 | **−0.024** | +0.061 (t=1.22, p=.22) |
| checkpoint-final | 7.38 | **−0.032** | +0.069 (t=1.23, p=.22) |

**θ-matched edge ≈ +0.065, t≈1.2 (ns).** The direction is right — movement-only is **negative**
(−0.024 to −0.040) across the whole sweep while the real run is +0.037, so the small gain that exists is
selection-driven, not same-magnitude drift — but the edge is **not significant**: the real gain (+0.037,
single seed) is too small relative to countdown's high per-prompt variance (77–82% clip) to resolve.
This is the honest limit of a seed-0 marginal cell, and it is **weaker** than the decisive edges on the
other cells (pydantic-Qwen +0.402 t=9.65; alphabet-Qwen +0.172 t=6.29; pydantic-LFM +0.148 t=4.21).
The null used pop-16 (validated against the pydantic-LFM pop-64 edge as a cheap proxy); a pop-64 null
and 3 seeds would tighten it, but would not change the sign.

## Efficiency — here ES is the long pole

**Verified from `token_budget.json` (2026-07-03, gap #6 — was smoke-estimated):**

| arm | wall-clock (seed) | per-step | tokens | peak VRAM |
|---|---|---|---|---|
| ES | **6.99 h** | **572 s/step × 44** (pop64 × eb16 × cap-1024 greedy — the verbose model makes the batched forward huge) | 89.2 M | 10.07 GB |
| GRPO | **2.45 h** | **17.2 s/step × 512** | 8.69 M | 11.53 GB |

The earlier smoke estimate (ES ~7.1 h @567 s/step, GRPO ~2.7 h @16.3 s/step) was on the nose for ES
but ~0.25 h high for GRPO (actual 2.45 h). ES = **10.3× GRPO's tokens, 2.85× its wall-clock**, but
0.87× its peak VRAM. Opposite of alphabet-Qwen (where ES is faster): cap-1024 greedy over a 64×2
population on a verbose model is the most expensive ES configuration in the study. Promoting to 3 seeds
≈ **18.9 h serial** (2 more seeds × 9.44 h). See `results/DIAGNOSTICS_KL_COMPUTE.md` for all 6 cells.

## Configs & artifacts

- **ES:** `configs/es_countdown_v3.toml` + `--model qwen3.5-0.8b --max-completion-length 1024`
  (pop64 · eb16 · mb16 · greedy-fitness · es_lr 1e-4 · trust 1.0 · noise 0.2 · 44 steps · save 11);
  run `outputs/qwen_countdown_sweep/es_countdown_v3_full_s0/` (eval.json + history.jsonl w/ θ_dev)
- **GRPO:** `--model qwen3.5-0.8b`, lr1e-4, gen16, per-device 2, grad-accum 8, cap1024, temp1.0, save 64;
  run `outputs/qwen_countdown_sweep/grpo_countdown_gen16_full_s0/` (eval.json)
- **Shuffle null (pop16, θ-matched):** `outputs/qwen_countdown_sweep/es_countdown_v3_full_s0_shuf_pop16/`
  (train `--es-shuffle-fitness --es-population 16 --es-steps 10 --save-steps 1`); joint eval + edge in
  `scratchpad/joint_countdown_eval.sh` / `joint_cd_final.log` / `joint_edge.py`
- **Base headroom / decode-cap history:** see [[qwen0p8b-countdown-cap-and-thinking]]

## Open items / caveats

1. **Single seed.** Promoting to 3 seeds ≈ 18.9 h serial single-GPU (verified: ES 6.99 h/seed, GRPO 2.45 h/seed).
   The row is flagged `1*` in the paper table.
2. **Shuffle edge is ns** (see above) — directionally consistent with selection but underpowered.
3. The GRPO +0.152 uses `grpo_countdown_gen16_full_s0` (cap1024, gen16); an earlier `cap2048_gen8`
   sweep went *negative* (−0.043) — the gen16/cap1024 recipe is the working one for this verbose model.
