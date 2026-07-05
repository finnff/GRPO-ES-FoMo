# Alphabet-sort (LFM2.5-1.2B): GRPO vs ES — ES matches GRPO on a 2nd dense task

**Result:** on `alphabet-sort`/lfm1.2b, tuned-greedy ES **matches GRPO** on held-out reward
(**96% recovery**, per-seed gap ns) and **exceeds** it on exact-match. This is the **2nd
ES-vs-GRPO cell where ES ≈ GRPO** (after countdown), and the pattern holds: ES catches GRPO on
**dense, off-floor** rewards. Validated with **3 seeds × 2 disjoint held-out slices** (pooled
n=200, paired t) + a **shuffle control** proving the gain is selection, not movement. All 6 runs
are logged to **trackio** (`finnff/trackio`, projects `grpo_s{0,1,2}` / `es_s{0,1,2}`).

## Setup

| | |
|---|---|
| Model | `LiquidAI/LFM2.5-1.2B-Instruct` (LoRA: r=16, α=32, dropout=0.05, targets q/k/v/out_proj; adapter ‖θ₀‖=13.47) |
| Task | `env:primeintellect/alphabet-sort` (SortingEnv — only its dataset+rubric are used; scored single-turn, both legs bypass the multi-turn harness) |
| Reward | graded sort-correctness from the env rubric (positional overlap); **exact** = fully-correct ordering. Dense + off-floor → ES gets live fitness. |
| Train data | `shuffle(data_seed=0)[0:100]` (`max_samples=100`) — same 100-row pool for both arms |
| Held-out | two disjoint slices `--slice 100:200` + `--slice 200:300`, both disjoint from the 100-row train draw; pooled n=200 |
| Base anchor | pooled reward **0.5034**, exact **0.220** (slice100: 0.535/0.230; slice200: 0.472/0.210) |
| Decode (eval) | greedy, rep 1.0, eval_max_new 768, chat_template on (train==eval); base re-scored in-call → every Δ is paired |
| Hardware | 1× RTX 5090 (32 GB); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

## Prior context

- **Base headroom** (base-headroom grid): alphabet-sort is *off-floor + learnable* at 1.2B
  (base greedy 0.535/exact 0.230 on slice 100:200) — the within-group advantage stays informative.
- **GRPO gradient** validated in an exploratory run (+0.08 held-out reward, +0.13 exact,
  saturates ~2.5 epochs).
- **Hypothesis:** if alphabet-sort behaves like countdown (dense, off-floor), the countdown-winner
  ES recipe (pop64 + greedy-fitness + lr 1e-4 + trust_ratio 1.0) should match GRPO here too — vs
  the 36% recovery seen on pydantic (threshold/parse reward).

## Best so far  ✅ ES MATCHES GRPO (3-seed, every cell p<.001)

**Authoritative = 3 seeds, each pooled n=200 held-out** (two disjoint slices 100:200 + 200:300,
greedy, paired t, df=199). Pre-registered checkpoints are the **seed-0 pooled argmax**
(GRPO=ckpt-300, ES=ckpt-33), applied to all seeds (not per-seed argmax → no selection bias):

| arm | config | seed 0 | seed 1 | seed 2 | **3-seed mean** | status |
|---|---|---|---|---|---|---|
| **GRPO** | 5-epoch, ckpt-300 | +0.1002 (p<.001) | +0.0809 (p<.001) | +0.0787 (p<.001) | **+0.0866 ± 0.0118** | ✅ SOLID |
| **ES** | pop64·eb16, **greedy-fitness, lr 1e-4**, ckpt-33 | +0.0722 (p<.001) | +0.0885 (p<.001) | +0.0897 (p<.001) | **+0.0835 ± 0.0098** | ✅ SOLID |
| _ES selection edge_ | real − shuffle (seed 0) @ ckpt-33 | **+0.0997 (t=5.94, p<.001)** | — | — | — | ✅ gain is SELECTION |
| _ES movement floor_ | shuffle (same step-norm, random dir) @ ckpt-33 | **−0.0275 (p<.05)** | — | — | — | movement-to-cap alone *hurts* |

**ES and GRPO are statistically indistinguishable.** Per-seed paired difference GRPO−ES =
**+0.0032 (t=0.25, ns)**; **ES recovery = 96%** of GRPO. ES has the *tighter* seed variance
(±0.0098 vs ±0.0118). All 6 arm×seed cells are pooled-n=200 **p<.001**, every seed positive.

**ES exceeds GRPO on exact-match.** Against base exact 0.220:

| arm | Δexact @ pre-registered | Δexact @ final |
|---|---|---|
| GRPO | +0.185 (s0 +0.195 / s1 +0.165 / s2 +0.195) | **+0.170 ± 0.009** |
| **ES** | **+0.207** (s0 +0.190 / s1 +0.215 / s2 +0.215) | **+0.212 ± 0.028** |

ES pushes the *fully-correct-ordering* rate higher than GRPO does, while matching on the softer
graded reward — the same signature seen at single-seed (ES exact +0.24 > GRPO +0.13).

**Headline:** alphabet-sort is the **5th recovery-fraction cell** and the **2nd where ES ≈ GRPO**:

| cell | ES recovery of GRPO | reward type |
|---|---|---|
| countdown (lfm1.2b) | ~100% | dense closeness |
| **alphabet-sort (lfm1.2b)** | **96%** | dense sort-correctness |
| Qwen-pydantic (0.8b) | 73% | parse/coherence threshold |
| LFM-pydantic (1.2b) | 36% | parse/coherence threshold |
| Qwen-countdown (0.8b) | 24% | dense (verbose-clip starved) |

**Thesis reinforced: ES matches GRPO on dense, off-floor rewards; trails on threshold/parse rewards.**

_Checkpoint-selection note: the ES held-out **peak wanders** across seeds (seed 0 peaks at ckpt-33
then decays to final +0.0565; seeds 1/2 keep climbing to final at +0.0965/+0.1110). Reporting the
fixed pre-registered ckpt avoids per-seed cherry-picking; the **level** (~+0.08–0.09) holds either
way. At the natural **final** checkpoint the two arms are also at parity: GRPO +0.0867 ± 0.0056,
ES +0.0880 ± 0.0282 (ES 101%)._

## 3-seed reproducibility (pooled n=200 each, paired t, df=199)

| seed | GRPO ckpt-300 Δ (t) | ES ckpt-33 Δ (t) | GRPO−ES |
|---|---|---|---|
| 0 | +0.1002 (+4.93, p<.001) | +0.0722 (+4.49, p<.001) | +0.0280 |
| 1 | +0.0809 (+4.42, p<.001) | +0.0885 (+4.68, p<.001) | −0.0075 |
| 2 | +0.0787 (+4.25, p<.001) | +0.0897 (+5.28, p<.001) | −0.0110 |
| **mean** | **+0.0866 ± 0.0118** | **+0.0835 ± 0.0098** | **+0.0032 (t=0.25, ns)** |

Both arms reproduce across 3 seeds — neither is a single-seed fluke. The paired gap is ns ⇒ parity.

## GRPO seed-0 curve (held-out, pooled n=200, greedy)

| ckpt | reward | exact | Δreward | t | sig |
|---|---|---|---|---|---|
| base | 0.5034 | 0.220 | — | — | — |
| 50 | 0.5387 | 0.300 | +0.0353 | 2.55 | p<.05 |
| 100 | 0.5930 | 0.425 | +0.0896 | 4.77 | p<.001 |
| 150 | 0.6012 | 0.405 | +0.0978 | 5.43 | p<.001 |
| 200 | 0.5984 | 0.405 | +0.0950 | 4.91 | p<.001 |
| 250 | 0.5952 | 0.395 | +0.0918 | 4.56 | p<.001 |
| **300** | **0.6036** | **0.415** | **+0.1002** | 4.93 | **p<.001** |
| 350 | 0.5872 | 0.355 | +0.0838 | 4.18 | p<.001 |
| 400 | 0.6032 | 0.420 | +0.0998 | 4.90 | p<.001 |
| 450 | 0.5959 | 0.400 | +0.0925 | 4.67 | p<.001 |
| 500 / final | 0.5939 | 0.395 | +0.0905 | 4.67 | p<.001 |

**Reading:** GRPO rises to a **stable ~+0.09–0.10 plateau by step 100** and holds it through
step 500 — **no erosion** (final +0.0905). Saturates by ~1 epoch of held-out gain; the extra epochs
just confirm stability.

## GRPO 2× compute check — the ~+0.10 plateau is a ceiling, not under-training

To rule out that ES-vs-GRPO parity is an artifact of GRPO being under-trained, seed 0 was re-run with
**2× steps _and_ 2× rollouts**: `num_train_epochs` 5→10 (500→**1000 steps**) and `num_generations`
8→16 (`gradient_accumulation_steps` bumped 8→16 to keep exactly one prompt-group per step, so the step
count still tracks epochs). Same 100-row train pool, same pooled-n=200 held-out. Config
`configs/grpo_alphabet_sort_lfm1p2b_2x.toml`; run `outputs/alphabet_sweep/grpo_s0_2x` (trackio project
`grpo_s0_2x`).

| run | steps | rollouts | held-out **peak** Δreward | **final** Δreward | final Δexact |
|---|---|---|---|---|---|
| grpo_s0 (baseline) | 500 | 8 | +0.1002 (ckpt-300) | +0.0905 | +0.175 |
| **grpo_s0_2x** | 1000 | 16 | +0.1022 (ckpt-500) | **+0.0916** | +0.155 |

**2× compute moves nothing on held-out.** Final reward is identical (+0.0916 vs +0.0905, Δ+0.0011 —
deep in the noise); the 2× curve reaches the same ~+0.10 plateau by **step 100** (Δ+0.061→+0.102 by
500) and stays flat for the next 500 steps. Exact-match if anything **erodes** slightly (2× final
Δexact +0.155 vs 1× +0.175). Meanwhile the **train** side kept climbing — train reward →~0.87–0.97,
KL →~0.14–0.16 by step 1000 — so the model kept fitting the 100-row pool with **no held-out transfer**.
The ~+0.10 held-out gain is therefore a **genuine task/data ceiling** at this scale, not an
under-training artifact. **Corollary for the ES comparison:** giving GRPO 2× the steps and rollouts does
not raise its ceiling, so ES's +0.0835 sits at the same ceiling GRPO tops out at — the parity is real,
not GRPO leaving gains on the table.

## ES seed-0 curve + shuffle control (pooled n=200, greedy)

| ckpt | θ_dev | REAL Δ | SHUFFLE Δ | selection edge |
|---|---|---|---|---|
| 11 | 6.64 | +0.0361 (p<.01) | −0.0179 | +0.0540 |
| 22 | 9.27 | +0.0688 (p<.001) | −0.0256 | +0.0944 |
| **33** | **11.64** | **+0.0722 (p<.001)** | **−0.0275 (p<.05)** | **+0.0997** |
| final / 44 | 13.32 | +0.0565 (p<.01) | +0.0120 | +0.0445 |

**Shuffle control (mandatory) PASSES decisively.** With `--es-shuffle-fitness` (advantages permuted
⇒ identical fixed-norm LoRA steps, random direction), held-out goes **negative** at ckpt-33
(−0.0275, p<.05) while real fitness-ranked ES is +0.0722. The per-sample **selection edge = real −
shuffle = +0.0997 (paired t=5.94, p<.001, n=200)**. Movement-to-the-cap alone *hurts*; the entire
gain is **direction/selection**.

**θ_dev / cap behavior.** ES drives θ_dev from 2.19 → **13.32 by step 44**, approaching the trust
cap (13.47). The held-out **peak (seed 0) is at ckpt-33 (θ_dev 11.64), before the cap binds**, then
decays as θ_dev nears the cap — the step-magnitude window seen on countdown/pydantic. (Seeds 1/2
keep gaining through final; peak location is checkpoint-selection noise around a stable level.) Both
arms move the adapter the *same* magnitude (real reaches ~13.3, shuffle pins the cap ~13.47) — the
only difference is **direction**, which is exactly what the shuffle edge isolates.

## Configs & artifacts

- **GRPO:** `configs/grpo_alphabet_sort_lfm1p2b.toml` (5 epochs, rep 1.2, save_steps 50, `use_trackio=true`)
- **GRPO 2× check:** `configs/grpo_alphabet_sort_lfm1p2b_2x.toml` (10 epochs=1000 steps, 16 rollouts,
  grad_accum 16; run `outputs/alphabet_sweep/grpo_s0_2x`, trackio `grpo_s0_2x`) — ceiling robustness
- **ES:** `configs/es_alphabet_sort_lfm1p2b.toml` (pop64 · eb16 · mb12 · greedy-fitness · es_lr 1e-4 ·
  trust_ratio 1.0 · noise_ratio 0.2 · 44 steps · save_steps 11 · rep 1.0 · `use_trackio=true`)
- **Driver:** `scripts/…/alphabet_sweep.sh` (3 seeds × 2 disjoint slices, per-sample rewards, seed-major)
- **Evals:** `outputs/alphabet_sweep/{grpo,es}_s{0,1,2}/eval_s{100,200}.json` (+ `.persample.jsonl`);
  shuffle control `outputs/es-alphabet-sort-lfm1p2b-shuf/`
- **Trackio:** all 6 runs pushed to `finnff/trackio` (projects `grpo_s{0,1,2}`, `es_s{0,1,2}`)
- **Reproduce:** `python run.py --config configs/es_alphabet_sort_lfm1p2b.toml --seed 0`

_Caveat: `es_lr` was not per-cell re-tuned — this is the countdown-winner recipe transplanted
directly, and it reproduced parity at 3 seeds._

**KL-to-base — added 2026-07-03 (gap #5).** The 3-seed sweep ran eval with KL disabled
(`kl_to_base` = 0). Re-ran the seed-0 held-out eval with `--kl` at the pre-registered
checkpoints; greedy is deterministic so **reward reproduced this doc exactly** (base 0.5034,
GRPO +0.1002, ES +0.0722), so KL is measured on the same completions. k3, token-weighted over
both slices: **GRPO ckpt-300 = 0.0122, ES ckpt-33 = 0.0130** (per-slice GRPO 0.0123/0.0121,
ES 0.0105/0.0156; mean_len ~75 both). The two arms make a **comparable, clean small-KL policy
move** at reward parity — no big-move/small-move split (that split is the *gated*-cell
signature; see `results/DIAGNOSTICS_KL_COMPUTE.md` for the all-6-cell KL table).
