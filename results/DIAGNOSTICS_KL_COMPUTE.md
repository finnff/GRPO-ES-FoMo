# Diagnostics: KL drift + compute accounting (all 6 cells)

Two report-gaps closed here (both zero-new-GPU except the alphabet KL re-eval, ~2 min):

- **Gap #5 — KL drift currency.** The two alphabet cells were evaluated with KL
  disabled (`kl_to_base` = `None`/0 in their `eval_s*.json`). Re-ran the seed-0
  held-out eval with `--kl` on the pre-registered checkpoints; **greedy is
  deterministic so reward reproduced the results docs to 4 decimals** (LFM base
  0.5034 / GRPO +0.1002 / ES +0.0722; Qwen base 0.4473 / GRPO +0.1297 / ES
  +0.1333), so the KL is measured on the exact completions the headline used.
  KL now exists for **all 6 cells**.
- **Gap #6 — compute accounting.** Harvested `token_budget.json` for every run
  (num_tokens / train_runtime / peak_vram), cross-checked each `num_tokens`
  against the raw logs (ES `history.jsonl` last cumulative `tokens`; GRPO
  `trainer_state.json` last `num_tokens`) — **all 36 runs agree within 1%**.
  This is the source for Fig A4 and the §5 cost bullet, and re-verifies the
  countdown wall-clock numbers that were flagged UNVERIFIED.

All numbers seed-0 for KL (drift diagnostic), seed-mean for compute. Hardware:
1× RTX 5090 (32 GB), serial. k3 KL estimator (`grpo_es/eval/kl.py`),
teacher-forcing the policy's own held-out completions adapter-on/adapter-off.

---

## 1. KL-to-base at the pre-registered checkpoint (seed-0, k3, token-weighted)

| cell | band | GRPO ckpt | **GRPO KL** | ES ckpt | **ES KL** | ES/GRPO | reading |
|---|---|---|---|---|---|---|---|
| countdown $\times$ LFM  | dense | 448   | **0.0049** | final | **0.0231** | 4.7× | ES higher — runs to the trust cap at `final` (θ_dev→13.3) |
| alphabet $\times$ LFM   | dense | 300   | **0.0122** | 33    | **0.0130** | 1.07× | comparable |
| alphabet $\times$ Qwen  | dense | 300   | **0.0149** | 11    | **0.0073** | 0.49× | ES ~½ GRPO — parity reward for half the drift |
| pydantic $\times$ LFM   | gated | 500   | **0.0409** | 40    | **0.0122** | 0.30× | GRPO 3.3× ES |
| pydantic $\times$ Qwen  | gated | 325   | **0.0556** | 36    | **0.0083** | 0.15× | GRPO 6.7× ES |
| countdown $\times$ Qwen | gated | final | **0.0034** | 33    | **0.0025** | 0.73× | both tiny (ES stalls early, clip-starved) |

**Reading (drift currency behind the exact-match gap).**
- **Gated cells (pydantic):** GRPO's policy move is **3–7× ES's** for its extra
  reward/exact-match — the "larger, higher-KL move buys disproportionately more
  exact-match" claim in §5 now has its KL number (pydantic-Qwen KL .056 vs .008;
  matches the memory note "GRPO ~5× farther, ~0.03–0.06 vs ES ~0.01").
- **Dense cells:** the two methods are **comparable in drift** at reward parity
  (alphabet-LFM .012/.013; alphabet-Qwen .015/.007 with ES *lower*). The one
  wrinkle is **countdown-LFM**, where ES's pre-registered ckpt is `final` (θ_dev
  at the cap) so its KL (.023) exceeds GRPO's mid-run ckpt-448 (.005) — an
  honest artifact of *where the pre-registered checkpoint sits on each arm's
  trajectory*, not a policy-drift blow-up (no hacking signature: len 932 vs base
  1088, reward +0.22 at seed-0).
- **countdown-Qwen:** both KLs are near-floor (.003/.003) — consistent with the
  cell where ES barely leaves base (ckpt-33 early peak) and GRPO also moves
  little; the 24% recovery is a *reward-shape/clip* story, not a drift story.

Per-slice KL (the two alphabet cells, from the re-eval):
- alphabet-LFM: GRPO 0.0123/0.0121 (s100/s200), ES 0.0105/0.0156 · mean_len ~75
- alphabet-Qwen: GRPO 0.0162/0.0136, ES 0.0070/0.0076 · mean_len ~75

Artifacts: `scratchpad/kl/kl_{lfm,qwen}_s{100,200}.json` (+ `.log`); pydantic /
countdown KL read from each run's existing `eval*.json`.

---

## 2. Compute accounting (token_budget.json, seed-mean; cross-checked vs raw logs)

Per run: ES = one big batched greedy forward over the whole population
(pop·eb·mb members × prompts); GRPO = narrow 8/16-way sampled decode. `steps`
differ by design (ES 44, GRPO 500/512).

| cell | arm | tokens | wall-clock | peak VRAM | steps | step time |
|---|---|---|---|---|---|---|
| countdown $\times$ LFM  | ES | 42.31M | 0.83h | 5.01 GB | 44  | 67.5s |
|                         | GRPO | 2.04M | 0.55h | 5.28 GB | 512 | 3.8s |
| alphabet $\times$ Qwen  | ES | 7.73M | 0.35h | 7.60 GB | 44  | 28.7s |
|                         | GRPO | 0.40M | 0.56h | 5.68 GB | 500 | 4.0s |
| alphabet $\times$ LFM   | ES | 8.30M | 0.10h | 4.00 GB | 44  | 7.9s |
|                         | GRPO | 0.38M | 0.11h | 5.37 GB | 500 | 0.6s |
| pydantic $\times$ Qwen  | ES | 116.32M | 9.61h | 13.70 GB | 44 | 786s |
|                         | GRPO | 8.85M | 1.37h | 11.79 GB | 500 | 9.8s |
| pydantic $\times$ LFM   | ES | 106.29M | 3.07h | 19.88 GB | 44 | 251s |
|                         | GRPO | 9.01M | 0.78h | 19.90 GB | 500 | 5.4s |
| countdown $\times$ Qwen*| ES | 89.16M | 6.99h | 10.07 GB | 44 | 572s |
|                         | GRPO | 8.69M | 2.45h | 11.53 GB | 512 | 17.2s |

\*countdown-Qwen = seed-0 only (all others seed-mean, n=3).

### ES/GRPO ratios

| cell | ES tokens / GRPO | ES wall / GRPO | ES VRAM / GRPO |
|---|---|---|---|
| countdown $\times$ LFM  | **20.7×** | 1.50× | 0.95× |
| alphabet $\times$ Qwen  | **19.2×** | **0.62×** (ES faster) | 1.34× |
| alphabet $\times$ LFM   | **22.0×** | 0.88× | **0.74×** |
| pydantic $\times$ Qwen  | 13.1× | **7.03×** | 1.16× |
| pydantic $\times$ LFM   | 11.8× | 3.96× | 1.00× |
| countdown $\times$ Qwen | 10.3× | 2.85× | 0.87× |

**Reading.**
- **Tokens:** ES generates **10–22× GRPO's tokens** every cell — it scores a
  whole population per step. The "~12×" in §5 is the pydantic-class figure
  (11.8×/13.1×); the short-completion dense cells run *higher* (19–22×) because
  GRPO's token count there is tiny (0.4M).
- **Wall-clock: the ordering INVERTS by task.** On short-completion cells ES is
  **at or below** GRPO wall-clock (alphabet-Qwen 0.62×, alphabet-LFM 0.88×) — one
  saturated forward beats bandwidth-bound narrow decode. On long-completion
  pydantic-class cells ES is **3–7× slower** (the 1024-token cap × 128-member pop
  dominates). So "neither dominates; choose by VRAM vs token budget" is correct,
  and the specific ~2/3 (alphabet-Qwen) / ~4× (pydantic-LFM) figures verify.
- **VRAM: cell-dependent, not uniformly lower for ES.** ES is lower on
  alphabet-LFM (0.74×) and countdown (0.87–0.95×) but *higher* on alphabet-Qwen
  (1.34×) and pydantic-Qwen (1.16×). The blanket "lower peak VRAM (forward-only)"
  is only half-true — safer to say ES has **no reference-model / optimizer-state
  memory** but its population forward can exceed GRPO's peak on wide-batch cells.

### Countdown wall-clock — VERIFIED (was flagged UNVERIFIED / smoke-measured)

| run | smoke estimate (caption, 2026-07-03) | **verified (token_budget.json)** |
|---|---|---|
| countdown-Qwen ES  | ~7.1h/seed @567s/step ×44 | **6.99h @572s/step ×44** ✓ |
| countdown-Qwen GRPO | ~2.7h/seed @16.3s/step ×512 | **2.45h @17.2s/step ×512** (was over-estimated) |
| countdown-LFM ES   | — | 0.83h @67.5s/step ×44 |
| countdown-LFM GRPO | — | 0.55h @3.8s/step ×512 |

ES estimate was on the nose (7.1h ≈ 6.99h); the GRPO smoke figure was ~0.25h
high (2.7 → **2.45h**). Promoting countdown-Qwen to 3 seeds therefore costs
**2 × (6.99 + 2.45) ≈ 18.9h serial**, not ~20h.

Harvester: `scratchpad/compute_harvest.py` (paths mirror `scripts/make_figures.py`
CELLS). Every `num_tokens` cross-check = OK.
