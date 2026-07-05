# Pydantic-adherence · LFM2.5-1.2B · GRPO vs ES

> **Two recipes live in this file.** The headline (V2, below) is the **pop64 + greedy-fitness
> winner** recipe (the P2 rerun that closes gap #3). The original **pop16 / sampled-fitness**
> cell — the source of the widely-cited "**36%**" — is preserved verbatim as the **Appendix (V1)**
> it supersedes. Base anchors differ slightly by recipe/date (V2 0.4397, V1 0.4421) from
> difficulty-file/rubric drift; recovery fractions are computed **within** each recipe.

---

# V2 — pop64 + greedy-fitness winner recipe (P2, closes gap #3)

**Question (gap #3):** the load-bearing weak endpoint of the density story was the
pydantic-LFM "**36%**" recovery cell — but it ran the *old* pop16 / sampled-fitness / 256-train
recipe, not the pop64 + greedy-fitness winner that carries countdown, alphabet, and qwen-pydantic.
**Is 36% a genuine model×task property, or a recipe artifact?**

This reruns the cell with the **frozen winner recipe**, matched to the qwen-pydantic protocol:
3 ES seeds + 3 matched-GRPO seeds + a seed-0 shuffle control, all scored on the **same** held-out
slice `500:600`.

**Answer: ~half artifact, half real.** The winner recipe lifts ES recovery from **36% → 50–57%**,
but does **not** reach qwen-pydantic's 73% — a genuine residual model×task gap remains. And ES is
now decisively positive on this cell (all 3 seeds, both seed-level *and* pooled tests), which the
old pop16 cell could only marginally show.

## Recipe (frozen)

| leg | config |
|---|---|
| **ES** | `configs/es_pydantic_adherence.toml` · pop64 · `--es-greedy-fitness` · lr 1e-4 · trust 1.0 · noise 0.2 · eval_batch 16 · member_batch 8 · **500 train** · **44 steps** · save 4 |
| **GRPO** | `configs/grpo_pydantic_adherence.toml` · gen 16 · lr 1e-4 · pdtb 2 · gacc 8 · temp 1.0 · rep 1.0 · **500 train** · save 25 → 500 steps |
| **Eval** | greedy · `--slice 500:600` · `--kl` · `--chat-template on` · max_new 1024 / max_prompt 2048 · base + every ckpt + final |

`--seed N` moves **only** the optimizer; train = `shuffle(data_seed=0)[0:500]` diff-0 pool
(`PYDANTIC_DIFFICULTY_KEEP_FILE`), **provably identical across all seeds and to qwen** (both legs
drop 656/1971 rows). Shared held-out base for all 6 runs: **reward 0.4397, exact 0.010**.
Machine split: ES s0/s1 + GRPO s0/s1 on remote 2×5090; **ES s2, shuffle s0, GRPO s2 local 1×5090**.

## Headline numbers (3 seeds)

Held-out Δ mean-reward vs shared base (graded pydantic rubric):

| | s0 | s1 | s2 | **mean ± SE** | seed-t | pooled per-sample t (n=300) | all>0 |
|---|---|---|---|---|---|---|---|
| **ES @peak** (ckpt-40) | +0.1462 | +0.1755 | +0.1459 | **+0.1559 ± 0.0098** | **15.9** | 7.82 | ✓ |
| **ES @final** (44)     | +0.1404 | +0.1121 | +0.1594 | **+0.1373 ± 0.0138** | 9.98 | 6.90 | ✓ |
| **GRPO @500**          | +0.2466 | +0.3082 | +0.2653 | **+0.2734 ± 0.0182** | 15.0 | — | ✓ |
| GRPO @peak             | +0.2840 | +0.3083 | +0.3108 | +0.3010 ± 0.0086 | 35.2 | — | ✓ |

Pre-registered peak = argmax of the **mean** ES curve across seeds = **checkpoint-40**
(mean +0.1559; ckpt-36 +0.154 is a tie). ES then **decays** to +0.137 @final — the
"ES peaks-then-erodes" pattern; GRPO climbs and holds (@500 = @final).

t_crit(df=2, two-tailed) = 4.303. **Both** the fragile seed-level test **and** the (over-tight,
gap #7) pooled per-sample test clear decisively for ES — this cell does not hinge on either
convention, unlike qwen-pydantic where seed-t=4.36 barely cleared.

### Recovery fraction — ES / GRPO (denominator = matched GRPO Δ@500)

| | value |
|---|---|
| mean ES **@peak** / mean GRPO@500 | **57%** |
| mean ES **@final** / mean GRPO@500 | **50%** |
| per-seed ES@final / GRPO@500 | 57% · 36% · 60% → mean **51% ± 7%** |
| old pop16/sampled cell (V1) | **36%** |
| qwen-pydantic (same recipe) | **73%** |

**DECISION RULE outcome:** 36% → **~50–57%** ⇒ the "36%" was **substantially a recipe artifact**
(the pop64+greedy winner roughly halves the gap to qwen), **but the cell does not close to qwen's
73%** ⇒ a **genuine residual model×task effect** persists (~16–23 points). The density story
survives, softened: LFM-pydantic is a real weak-ish endpoint, not an artifactual one.

### Paired seed gap — GRPO@500 − ES@final

per seed +0.1062 / +0.1961 / +0.1059 → mean **+0.1361 ± 0.0300, seed-t 4.53** (> 4.303). The
"ES trails GRPO here" direction is statistically real (as on qwen). Using ES@peak narrows it to
+0.118. s1 is the recovery outlier (36%): lowest ES@final, highest GRPO.

## Shuffle control (selection, not movement)

Shuffle-s0 = winner recipe + `--es-shuffle-fitness` (permutes the per-step fitness→member
assignment, killing selection while preserving movement). θ_dev climbed to the **cap (13.14+)**,
identical to the real run's trajectory — same distance travelled.

| | Δreward |
|---|---|
| shuffle s0 @final | **−0.0076** |
| shuffle s0 @ckpt-40 | +0.0095 |
| shuffle s0 best (any ckpt) | +0.0124 |

Shuffle Δ oscillates around **zero** (range −0.028 … +0.012): identical movement, **zero** held-out
gain ⇒ gain is **selection**, not drift magnitude.

**Selection edge** (same-seed, paired per-sample, s0):
- @final: real +0.1404 − shuffle −0.0076 = **+0.148**, t=4.21 (n=100, p<0.001)
- @ckpt-40: **+0.137**, t=3.99 (n=100, p<0.001)

3-seed-mean-ES − shuffle: +0.145 (final) / +0.146 (peak). Mirrors the qwen kill-shot (+0.1715),
now on the recipe we headline (the old edge +0.127 was on the pop16/sampled recipe).

## Fingerprints (optimizer signatures)

| | ES | GRPO | ratio |
|---|---|---|---|
| Δexact-match | +0.127 | +0.420 | GRPO **3.3×** |
| KL(adapter‖base) | 0.014 | 0.053 | GRPO **3.7×** |

GRPO buys most of its edge in **exact JSON validity** (the parse signature — qwen ~2×, here ~3×);
ES lifts the graded/partial reward with far less function-space drift. ES KL ≤0.014, clip≈0 —
capped/greedy regime, **no reward hacking**.

## Compute accounting (gap #6 harvest — forward tokens, no extra GPU)

Per seed (from each run's `token_budget.json`):

| method | forward tokens/seed | steps | wall-clock/seed | tok/s | peak VRAM |
|---|---|---|---|---|---|
| **ES** | **106.3 M** | 44 | **3.07 h** | ~9.6 k | ~20.0 GiB |
| **GRPO** | **9.0 M** | 500 | **0.78 h** | ~3.3 k | ~19.9 GiB |
| ratio ES/GRPO | **11.8×** | — | **4.0×** | — | ≈ equal |

Per unit held-out reward: GRPO ≈ **23× more token-efficient** (+0.273 for 9.0 M tokens vs ES +0.137
for 106.3 M). ES is the forward-token long pole here (as on qwen-pydantic; opposite of alphabet).
VRAM parity — no ES memory advantage on this cell.

## Provenance / reproduce (V2)

- Local: `outputs/lfm_pydantic_p2/{es,grpo}_lfm_pydantic_full_s2`, `es_lfm_pydantic_full_s0_shuf`.
- Remote→rsynced: `..._s0`, `..._s1` (both methods) — protocol-verified identical (base 0.4397/0.010,
  greedy, max_new 1024, 12 ES / 22 GRPO adapters, all → checkpoint-final).
- Drivers: `scripts/lfm_pydantic_2gpu_{es,grpo}.sh` (auto-eval). Each dir has `eval.json` +
  `persample.jsonl` + `token_budget.json` + `history.jsonl`.

## Closes / leaves open

- **Closes gap #3**: 36% is ~half recipe artifact, ~half genuine — density story survives, nuanced.
- **Adds** an LFM-pydantic shuffle control on the headline recipe (was pop16-only).
- **Open**: qwen-pydantic shuffle control (separate ~10h qwen-ES run); shuffle controls remain
  seed-0-only across cells (gap #1); β→0 two-sided hacking (gap #4, descoped to coda).

---
---

# APPENDIX (V1) — original pop16 / sampled-fitness cell (SUPERSEDED by V2 above)

> The "**36%**" number originates here. Kept verbatim for provenance; the V2 winner recipe above
> is the current cell. Note V1 base anchor 0.4421 (vs V2 0.4397) and 256-train / 48-step / pop16.

Appendix table for the report. All numbers are held-out, difficulty-0, same data and budget for both
arms. Full debugging trail in `PYDANTIC_ES_DEBUGGING.md` (§7) and `PYDANTIC_ES_REVELATIONS.md`.

## Setup

| | |
|---|---|
| Model | `LiquidAI/LFM2.5-1.2B-Instruct` (LoRA: r=16, α=32, dropout=0.05, targets q/k/v/out_proj; adapter ‖θ₀‖=13.46) |
| Task | `env:primeintellect/pydantic-adherence` (emit JSON validating against a per-sample Pydantic schema) |
| Reward | graded rubric = fraction of model fields that validate (`grpo_es/rewards/pydantic_graded.py`); dense, not the env's binary |
| Difficulty filter | difficulty-0 rows only (`PYDANTIC_DIFFICULTY_KEEP_FILE`, ~1.3k of 1971), AND schema-loadable |
| Train prompts | 256 unique per seed = `shuffle(seed)[0:256]` |
| Held-out | `[500:600]` = 100 prompts, disjoint from train (500 ≥ 256) |
| Base anchor | reward **0.4421**, exact-match **0.070** (same slice) |
| Decode (eval) | greedy (do_sample off — the configured temp 0.8 is inert under greedy decode), max_new 1024, max_prompt 2048; n=100 paired |
| Seeds | 0, 1, 2 |
| Hardware | 1× RTX 5090 (32 GB), env `FoMo-RL` |

## Hyperparameters

| | **GRPO** | **ES** |
|---|---|---|
| LR | 3e-5 | es_lr 1e-4 |
| KL / trust | β = 0.02 | trust_ratio 1.0 → cap = ‖θ₀‖ = 13.46 |
| Noise | — | noise_ratio 0.2 → σ = 1.94e-3, step-noise-norm 2.69 |
| Batch | num_gen 8, per-device 1, grad-accum 8 (1 prompt-group/step) | population 16×2 (antithetic), eval_batch 8, member_batch 16 |
| Steps | 1 epoch → **256** optimizer steps (save 25) | **48** ES steps (matched endpoint; s0 also ran to 96) (save 24) |
| Lengths | max_prompt 2048, max_completion 1024, chat_template on | (same) |
| Rollouts / seed | 256 × 8 = **2,048** | 48 × 32 × 8 = **12,288** (~14.5M generated tokens) |

## Compute & wall-time (per seed)

| arm | train steps | train wall | eval wall | peak VRAM |
|---|---|---|---|---|
| GRPO | 256 | ~12.7 min | base+final ~1 min (s0 full curve, 13 ckpts: ~5 min) | ~14.3 GB (measured) |
| ES | 48 | ~25 min (~31 s/step) | ~1 min | < GRPO (forward-only: no backprop / optimizer state) |

ES does **~6× the generations** and **~2× the wall-clock** of GRPO to reach its endpoint, yet lands at 36%
of GRPO's gain (below). (ES s0 was extended to 96 steps ≈ 47 min — it eroded, see controls.)

## Held-out results

Δ = vs base reward 0.4421; exact = absolute exact-match (base 0.070).

| seed | GRPO Δreward | GRPO exact | ES Δreward | ES exact |
|---|---|---|---|---|
| 0 | +0.1551 | 0.230 | +0.0986 | 0.140 |
| 1 | +0.2119 | 0.240 | +0.0433 | 0.070 |
| 2 | +0.2216 | 0.270 | +0.0672 | 0.110 |
| **mean** | **+0.1962 ± 0.0359** | **0.247** | **+0.0697 ± 0.0277** | **0.107** |
| seed-t (2 df) | **9.46** | | **4.35** (p < 0.05) | |

**Matched ratio: ES recovers 36% of GRPO's held-out gain (+0.0697 / +0.1962) on identical data and budget.**
GRPO also moves exact-match decisively (0.070 → ~0.247); ES barely touches it (0.070 → ~0.107, and seed 1
returns to base). The GRPO seed-0 curve climbs then plateaus without erosion (peak +0.175 @ step 75, settles
+0.155 through step 256); ES peaks then decays (s0: +0.0986 @ step 48 → +0.0550 @ step 96).

## Controls (why the ES +0.070 is real, and bounded)

| control | config | step-48 Δreward | reading |
|---|---|---|---|
| **Shuffle** (s0) | same cap/lr, per-step advantages permuted → same step-norm, random direction | **−0.0280** | selection edge = +0.0986 − (−0.0280) = **+0.1266** (paired t=3.58). The gain is direction (selection), not same-norm movement. |
| **Uncapped** (s0) | trust_ratio 4.0 (cap ~54) | **−0.3279** @ step 96 (KL 0.835, len 1010, exact 0.010) | removing the cap → monotonic collapse into the token-spam reward-hacking basin. **The cap is load-bearing.** |

## Verdict (V1)

ES on this cell is **regime-dependent**: null at low KL (movement floor), a real selection-driven
**+0.070 (3-seed, all positive, p < 0.05 = 36% of matched GRPO)** in the capped forced-KL window, and
destructive uncapped. GRPO is the clear winner here (+0.196, t=9.46, decisive exact-match lift) at lower
compute, but the "ES is a dead end on this task" claim is false: it has a usable, cap-gated window.

---
*Repro (V1): `scratchpad/grpo_diff0.sh` (GRPO), `es_diff0_big_rep.sh` (ES s1/s2), `es_diff0_shuf_big.sh`
(shuffle), `es_diff0_grow.sh` (uncapped). Evals: `outputs/prime_sweep/pydantic/eval_{grpo_diff0,diff0_big,
diff0_shuf_big,diff0_grow}_s*.json`. Configs: `configs/grpo_pydantic_adherence.toml` (max_samples→256),
`configs/es_pydantic_adherence.toml` (+ CLI overrides above).*
