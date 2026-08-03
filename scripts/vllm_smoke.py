"""M0 compat spike for the opt-in vLLM backend (see requirements-vllm.txt).

One model x engine combination per invocation — separate processes keep the
VRAM accounting honest (in-process vLLM teardown is best-effort):

    conda activate FoMo-RL-vllm
    python scripts/vllm_smoke.py --engine vllm --model Qwen/Qwen3.5-0.8B \
        --adapter outputs/sweep/e9_es_mmlu_qwen/checkpoint-final
    python scripts/vllm_smoke.py --engine hf --model Qwen/Qwen3.5-0.8B
    python scripts/vllm_smoke.py --engine vllm --model LiquidAI/LFM2.5-1.2B-Instruct \
        --adapter outputs/es-alphabet-sort-lfm1p2b/checkpoint-final   # conv-LoRA test
    python scripts/vllm_smoke.py --engine hf --model LiquidAI/LFM2.5-1.2B-Instruct

It answers, in order: does vLLM load the model natively; greedy + sampled
spot-check; population-scale throughput vs the HF `runner.generate` baseline;
does per-request LoRA serve a REAL trained checkpoint (the LFM one targets
`out_proj`, which on LFM2 includes the conv blocks — the known risk); and the
adapter hot-load latency that feeds the ES per-step overhead estimate.

FINDINGS (fill in per run; keep the last full sweep here):
    2026-07-10, vllm 0.24.0 / torch 2.11.0+cu130 / transformers 5.13.0, RTX 5090:
    - vllm<=0.18 (TRL's declared cap) is a dead end: it pins transformers 4.x,
      which does not know the qwen3_5 architecture (HF-side load fails).
    - Both models load natively (no model_impl="transformers" needed).
    - Greedy base parity: Qwen vLLM completion byte-identical to HF for the
      first 160 chars on this prompt set.
    - Qwen3.5-0.8B 128x256 greedy: vLLM 21.7k tok/s vs HF 3.5k = 6.1x.
    - LFM2.5-1.2B  128x256 greedy: vLLM 32.8k tok/s vs HF 8.7k = 3.7x.
    - LFM conv-LoRA (alphabet-sort ckpt, targets incl. conv out_proj) SERVES
      and IS APPLIED (adapter visibly changes output vs base) — the risk-#3
      "conv-LoRA unservable" fallback is not needed.
    - LoRA serving is faithful: a known-degenerate Qwen sweep adapter
      (e9_es_mmlu_qwen) produces the same garbage under vLLM as under HF PEFT.
    - Adapter hot-load: 0.45s (Qwen) / 22.6s (LFM, one-time punica/graph
      warmup on the FIRST LoRA); steady-state fresh-adapter load+64-token
      generate = 0.09s => per-step overhead of 128 fresh member adapters is
      seconds, noise against a 786s HF step.
    - SamplingParams(seed=...) per request accepted; LoRARequest(name, id,
      path) signature; ids never reused (cache key).
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grpo_es.eval.runner import DecodeParams, load_tokenizer  # noqa: E402

_WORDS = (
    "apple banana cherry date elder fig grape kiwi lemon mango nectar olive "
    "peach quince rasp straw tang ugli vanilla walnut xigua yam zest amber "
    "birch cedar dahlia ember fern garnet hazel iris jade"
).split()


def build_prompts(tok, n: int) -> list[str]:
    rng = random.Random(0)
    prompts = []
    for _ in range(n):
        words = rng.sample(_WORDS, 8)
        q = (
            "Sort the following words in alphabetical order and explain each "
            "comparison step by step: " + ", ".join(words)
        )
        prompts.append(
            tok.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return prompts


def run_hf(args, tok, prompts, decode) -> None:
    from grpo_es.eval.runner import generate, load_model

    model = load_model(args.model, args.adapter or "base")
    t0 = time.perf_counter()
    gen = generate(model, tok, prompts, decode, seed=0, batch_size=args.hf_gen_batch)
    dt = time.perf_counter() - t0
    report("hf", args, gen, dt)


def run_vllm(args, tok, prompts, decode) -> None:
    from grpo_es.vllm_backend import VllmEngine

    engine = VllmEngine(
        args.model,
        tok,
        seed=0,
        gpu_memory_utilization=0.85,
        max_model_len=args.max_prompt + args.max_new,
        enable_lora=bool(args.adapter),
        max_loras=16,
        max_lora_rank=16,
    )
    lora_requests = None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        # Hot-load latency: the first request for a fresh id reads the dir.
        probe = LoRARequest("probe", engine.next_lora_id(), args.adapter)
        t0 = time.perf_counter()
        engine.generate(
            prompts[:1],
            DecodeParams(decode="greedy", max_new=8, max_prompt=args.max_prompt),
            lora_requests=[probe],
        )
        print(f"[vllm] adapter hot-load + 8 tokens: {time.perf_counter() - t0:.2f}s")
        req = LoRARequest("smoke", engine.next_lora_id(), args.adapter)
        lora_requests = [req] * len(prompts)

    # Sampled spot-check (2 prompts) — exercises the seed/sampling path.
    sampled = engine.generate(
        prompts[:2],
        DecodeParams(decode="sample", temperature=0.8, max_new=48, max_prompt=args.max_prompt),
        seeds=[1, 2],
        lora_requests=lora_requests[:2] if lora_requests else None,
    )
    print(f"[vllm] sampled spot-check: {sampled.completions[0][:100]!r}")

    t0 = time.perf_counter()
    gen = engine.generate(prompts, decode, lora_requests=lora_requests)
    dt = time.perf_counter() - t0
    report("vllm", args, gen, dt)
    engine.shutdown()


def report(tag, args, gen, dt) -> None:
    print(f"[{tag}] first completion: {gen.completions[0][:160]!r}")
    print(
        f"[{tag}] {args.model} adapter={args.adapter or 'base'}: "
        f"{len(gen.completions)} rollouts x <= {args.max_new} new tokens in "
        f"{dt:.1f}s -> {gen.tokens / dt:,.0f} tok/s (prompt+gen), "
        f"clipped {sum(gen.clipped)}/{len(gen.clipped)}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--engine", choices=("hf", "vllm"), default="vllm")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter", default=None, help="LoRA checkpoint dir to serve")
    p.add_argument("--batch", type=int, default=128, help="rollouts per timing run")
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--max-prompt", type=int, default=512)
    p.add_argument("--hf-gen-batch", type=int, default=32, help="HF chunk size")
    args = p.parse_args()

    tok = load_tokenizer(args.model)
    prompts = build_prompts(tok, args.batch)
    decode = DecodeParams(decode="greedy", max_new=args.max_new, max_prompt=args.max_prompt)
    (run_hf if args.engine == "hf" else run_vllm)(args, tok, prompts, decode)


if __name__ == "__main__":
    main()
