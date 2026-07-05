# Alphabet-sort (Qwen3.5-0.8B): GRPO vs ES — ES matches GRPO on a 2nd model

**Result:** on `alphabet-sort`/qwen3.5-0.8b, tuned-greedy ES **matches GRPO** on held-out reward
(**97–107% recovery**, per-seed gap ns at both checkpoints) and **exceeds** it on exact-match. This
reproduces the LFM-1.2B alphabet-sort finding **on a second, different-family model** — making
alphabet-sort the **2nd task, and this the 3rd overall cell, where ES ≈ GRPO** (after
countdown-lfm1.2b and alphabet-lfm1.2b). The dense-off-floor thesis holds across model family.
Validated with **3 seeds × 2 disjoint held-out slices** (pooled n=200, paired t) + a **shuffle
control** proving the gain is selection, not movement. All runs logged to **trackio**
(`finnff/trackio`, projects `qwen_{grpo,es}_s{0,1,2}` + `qwen_es_s0_shuf`).

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen3.5-0.8B` (LoRA: r=16, α=32, dropout=0.05, targets q/k/v/out_proj; adapter ‖θ₀‖=11.30) |
| Task | `env:primeintellect/alphabet-sort` (SortingEnv — only its dataset+rubric are used; scored single-turn, both legs bypass the multi-turn harness) |
| Reward | graded sort-correctness from the env rubric (positional overlap); **exact** = fully-correct ordering. Dense + off-floor → ES gets live fitness. |
| Train data | `shuffle(data_seed=0)[0:100]` (`max_samples=100`) — same 100-row pool for all seeds/arms (`--seed` moves only the optimizer/sampling, `data_seed` pinned) |
| Held-out | two disjoint slices `--slice 100:200` + `--slice 200:300`, both disjoint from the 100-row train draw; pooled n=200 |
| Base anchor | pooled reward **0.4473**, exact **0.315** (slice100: 0.4179/0.290; slice200: 0.4766/0.340), mean len ~73 tok |
| Decode (eval) | greedy, rep 1.0, chat_template on (thinking auto-off via the 0.8B template's `enable_thinking=False`); base re-scored in-call → every Δ is paired |
| Hardware | 1× RTX 5090 (32 GB); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

## Qwen-specific decode note (why the two legs differ in one knob)

Qwen has a **sampling-only repetition-loop pathology**: at the default `temperature=1.0`, ~40% of
GRPO's 8 sampled rollouts degenerate into runaway repeats that clip the completion cap and score 0,
starving GRPO (all-zero groups ⇒ zero advantage). **GRPO** therefore runs at `temperature=0.7`
(+ rep 1.2, cap 512) — a qwen-specific decode fix, parallel to qwen-countdown needing `max_new=1024`.
**ES is immune**: `es_greedy_fitness=true` scores GREEDY rollouts, and qwen greedy on alphabet is
clean (base clip 0%, len ~73), so ES needs **no decode hack** and keeps rep at the default 1.0 —
matching the greedy rep-1.0 held-out objective. **Eval is greedy for both arms**, so this does not
affect the held-out comparison.

## Best so far  ✅ ES MATCHES GRPO (3-seed, every cell p<.001)

**Authoritative = 3 seeds, each pooled n=200 held-out** (two disjoint slices 100:200 + 200:300,
greedy, paired t, df=199). Pre-registered checkpoints are the **seed-0 pooled argmax**
(GRPO=ckpt-300, ES=ckpt-11), applied to all seeds (not per-seed argmax → no selection bias):

| arm | config | seed 0 | seed 1 | seed 2 | **3-seed mean** | status |
|---|---|---|---|---|---|---|
| **GRPO** | 5-epoch, temp 0.7, ckpt-300 | +0.1297 (p<.001) | +0.1340 (p<.001) | +0.1115 (p<.001) | **+0.1251 ± 0.0120** | ✅ SOLID |
| **ES** | pop64·eb16, **greedy-fitness, lr 1e-4**, ckpt-11 | +0.1333 (p<.001) | +0.1325 (p<.001) | +0.1366 (p<.001) | **+0.1341 ± 0.0022** | ✅ SOLID |
| _ES selection edge_ | real − shuffle (seed 0) @ ckpt-11 | **+0.1715 (t=6.29, p<1e-8)** | — | — | — | ✅ gain is SELECTION |
| _ES movement floor_ | shuffle (same-magnitude, random dir) @ ckpt-11 | **−0.0382 (ns-neg)** | — | — | — | movement alone doesn't help |

**ES and GRPO are statistically indistinguishable.** Per-seed paired difference at the
pre-registered peaks GRPO−ES = **−0.0091 (t=−1.11, p=0.38, ns)** ⇒ **ES recovery = 107%**; at the
natural **final** checkpoint GRPO−ES = **+0.0039 (t=2.01, p=0.18, ns)** ⇒ **ES recovery = 97%**.
Either way the gap is ns = **parity**. ES has **dramatically tighter seed variance** (±0.0022 vs
GRPO ±0.0120 at the peak). All arm×seed cells are pooled-n=200 **p<.001**, every seed positive.

**ES exceeds GRPO on exact-match.** Against base exact 0.315:

| arm | Δexact @ pre-registered | Δexact @ final |
|---|---|---|
| GRPO | +0.082 (s0 +0.095 / s1 +0.105 / s2 +0.045) | +0.092 (s0 +0.090 / s1 +0.105 / s2 +0.080) |
| **ES** | **+0.112** (s0 +0.110 / s1 +0.110 / s2 +0.115) | **+0.107** (s0 +0.110 / s1 +0.105 / s2 +0.105) |

ES pushes the *fully-correct-ordering* rate higher than GRPO does while matching on the softer graded
reward — the **same signature as the LFM cell** (there ES exact +0.212 > GRPO +0.170).

**Headline:** alphabet-sort now reproduces **on two models**, and this is the **6th recovery-fraction
cell / 3rd where ES ≈ GRPO**:

| cell | ES recovery of GRPO | reward type |
|---|---|---|
| countdown (lfm1.2b) | ~100% | dense closeness |
| alphabet-sort (lfm1.2b) | 96% | dense sort-correctness |
| **alphabet-sort (qwen0.8b)** | **97–107%** | dense sort-correctness |
| Qwen-pydantic (0.8b) | 73% | parse/coherence threshold |
| LFM-pydantic (1.2b) | 36% | parse/coherence threshold |
| Qwen-countdown (0.8b) | 24% | dense (verbose-clip starved) |

**Thesis reinforced across model families: ES matches GRPO on dense, off-floor rewards; trails on
threshold/parse rewards.**

_Checkpoint convention note: the pre-registered GRPO peak (ckpt-300, from seed-0 argmax) lands in a
per-seed **dip** for seed 2 (+0.1115; seed 2 actually peaks at ckpt-400 +0.1372), which inflates
GRPO's peak variance (±0.0120) and is why ES "wins" 107% at the peak. At the **final** checkpoint both
arms are stable and tight (GRPO +0.1314 ± 0.0039, ES +0.1275 ± 0.0032) → the fairest comparison, still
parity (97%). The **level** (~+0.125–0.135) holds either way._

## 3-seed reproducibility (pooled n=200 each, paired t, df=199)

| seed | GRPO ckpt-300 Δ (t) | ES ckpt-11 Δ (t) | GRPO−ES @peak | GRPO final Δ | ES final Δ | GRPO−ES @final |
|---|---|---|---|---|---|---|
| 0 | +0.1297 (+5.01, p<.001) | +0.1333 (+5.03, p<.001) | −0.0036 | +0.1286 | +0.1285 | +0.0001 |
| 1 | +0.1340 (+4.90, p<.001) | +0.1325 (+5.03, p<.001) | +0.0015 | +0.1358 | +0.1300 | +0.0058 |
| 2 | +0.1115 (+4.01, p<.001) | +0.1366 (+4.97, p<.001) | −0.0251 | +0.1297 | +0.1239 | +0.0058 |
| **mean** | **+0.1251 ± 0.0120** | **+0.1341 ± 0.0022** | **−0.0091 (t=−1.11, ns)** | **+0.1314 ± 0.0039** | **+0.1275 ± 0.0032** | **+0.0039 (t=2.01, ns)** |

Both arms reproduce across 3 seeds — neither is a single-seed fluke. Both paired gaps are ns ⇒ parity.

## GRPO seed-0 curve (held-out, pooled n=200, greedy)

| ckpt | reward | exact | Δreward | t | sig |
|---|---|---|---|---|---|
| base | 0.4473 | 0.315 | — | — | — |
| 50 | 0.4979 | 0.355 | +0.0506 | 1.73 | ns |
| 100 | 0.5217 | 0.310 | +0.0745 | 2.27 | p<.05 |
| 150 | 0.5634 | 0.390 | +0.1162 | 4.24 | p<.001 |
| 200 | 0.5540 | 0.385 | +0.1068 | 3.49 | p<.001 |
| 250 | 0.5682 | 0.400 | +0.1209 | 4.39 | p<.001 |
| **300** | **0.5769** | **0.410** | **+0.1297** | 5.01 | **p<.001** |
| 350 | 0.5767 | 0.420 | +0.1294 | 4.70 | p<.001 |
| 400 | 0.5732 | 0.410 | +0.1259 | 4.49 | p<.001 |
| 450 | 0.5751 | 0.410 | +0.1278 | 4.58 | p<.001 |
| 500 / final | 0.5758 | 0.405 | +0.1286 | 4.68 | p<.001 |

**Reading:** GRPO climbs to a **stable ~+0.13 plateau by step 150** and holds it through step 500 —
**no erosion** (final +0.1286). qwen reaches a *higher* reward gain than LFM here (+0.13 vs +0.10),
off a lower base (0.447 vs 0.503).

## ES seed-0 curve + shuffle control (pooled n=200, greedy)

| ckpt | θ_dev (real) | REAL Δ | SHUFFLE Δ | selection edge |
|---|---|---|---|---|
| **11** | **4.34** | **+0.1333 (p<1e-6)** | **−0.0382 (ns-neg)** | **+0.1715** |
| 22 | 5.93 | +0.1114 (p<.001) | −0.0597 (p<.01) | — |
| 33 | 6.47 | +0.1089 (p<.001) | +0.0033 (ns) | — |
| final / 44 | 7.27 | +0.1285 (p<1e-5) | +0.0005 (ns) | — |

**Shuffle control (mandatory) PASSES decisively.** With `--es-shuffle-fitness` (advantages permuted
⇒ same-magnitude LoRA steps, random direction), held-out sits **flat-to-negative** across all
checkpoints (best +0.0033, ckpt-11 −0.0382) while real fitness-ranked ES is +0.1333 at ckpt-11. The
per-sample **selection edge = real − shuffle = +0.1715 (paired t=6.29, p=2e-9, n=200)** — larger and
more significant than the LFM cell's +0.0997. The entire gain is **direction/selection**, not movement.

**Movement-magnitude kill-shot.** The shuffle control drifts the adapter **farther** from init than
the real runs — θ_dev **9.49** at step 44 vs real 7.06–7.91 — yet delivers **zero** held-out gain
(+0.0005 final). More movement, no benefit: it is which direction ES steps, chosen by fitness ranking,
that produces the entire effect. Real ES peaks **early** (ckpt-11, θ_dev 4.34) and stays strong to
final (θ_dev 7.27, well under the cap 11.30) — unlike LFM, qwen ES never approaches its trust cap in
44 steps, so there is **no late θ_dev→cap decay** here.

## Efficiency — ES saturates the GPU, GRPO underfeeds it

| arm | train wall-clock | GPU util | power | why |
|---|---|---|---|---|
| GRPO | ~33–35 min (500 steps) | 40–60% | 125–210 W | 8-sequence generation batch = memory-bandwidth-bound narrow decode |
| **ES** | **~20–27 min (44 steps)** | **99%** | **~410 W** | whole population (128 members × 16 prompts) batched into one greedy forward pass |

ES is both **faster in wall-clock** and **fully utilizes the accelerator**, directly the low-GPU-power
effect observed on the GRPO leg. (ES step ~21–28 s; `empty=0.00`, `mean_len` ~74–84 throughout — no
degenerate rollouts.)

## Configs & artifacts

- **GRPO:** `configs/grpo_alphabet_sort_qwen0p8b.toml` (5 epochs, **temp 0.7**, rep 1.2, cap 512, save_steps 50, `use_trackio=true`)
- **ES:** `configs/es_alphabet_sort_qwen0p8b.toml` (pop64 · eb16 · mb12 · greedy-fitness · es_lr 1e-4 ·
  trust_ratio 1.0 · noise_ratio 0.2 · 44 steps · save_steps 11 · rep 1.0 · `use_trackio=true`) — IDENTICAL population/batch params to the LFM cell
- **Driver:** `scratchpad/qwen_validate.sh` (shuffle control + seeds 1–2, each train + eval on 2 disjoint slices, per-sample); aggregation `scratchpad/qwen_agg.py`
- **Evals:** `outputs/alphabet_qwen/qwen_{grpo,es}_s{0,1,2}/eval_s{100,200}.json` (+ `.persample.jsonl`);
  shuffle control `outputs/alphabet_qwen/qwen_es_s0_shuf/`
- **Trackio:** all runs pushed to `finnff/trackio` (projects `qwen_grpo_s{0,1,2}`, `qwen_es_s{0,1,2}`, `qwen_es_s0_shuf`; project name = output-dir basename)
- **Reproduce:** `python run.py --config configs/es_alphabet_sort_qwen0p8b.toml --seed 0`

_Caveat: `es_lr` was not per-cell re-tuned — this is the countdown-winner recipe transplanted directly
(identical to the LFM alphabet cell), and it reproduced parity at 3 seeds on a different model family._

**KL-to-base — added 2026-07-03 (gap #5).** The sweep ran eval with KL disabled (`kl_to_base` = 0).
Re-ran the seed-0 held-out eval with `--kl` at the pre-registered checkpoints; greedy is deterministic
so **reward reproduced this doc exactly** (base 0.4473, GRPO +0.1297, ES +0.1333), so KL is measured on
the same completions. k3, token-weighted over both slices: **GRPO ckpt-300 = 0.0149, ES ckpt-11 =
0.0073** (per-slice GRPO 0.0162/0.0136, ES 0.0070/0.0076; mean_len ~75 both). **ES reaches parity
reward for ~half the policy drift** (KL 0.49× GRPO) — the dense-cell mirror of the gated cells, where it
is GRPO whose larger KL buys the extra exact-match. See `results/DIAGNOSTICS_KL_COMPUTE.md` for the
all-6-cell KL table.
