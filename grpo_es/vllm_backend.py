"""Opt-in vLLM generation backend (ES fitness + eval; GRPO rides TRL's own).

Plain HF ``eval.runner.generate`` stays the path of record — this module only
exists behind ``--use-vllm`` for future runs where wall-clock matters more
than numeric comparability with the paper's runs (see GRPO_ES_ARCHITECTURE.md
§5). Design constraints it honors:

- Prompts are tokenized HERE with the HF tokenizer (same right-side truncation
  to ``max_prompt`` as ``runner.generate``) and submitted as token ids — vLLM's
  own ``truncate_prompt_tokens`` keeps the LAST k tokens, the opposite of the
  HF path, and would silently change what the model sees.
- Completions are detokenized HERE with ``tok.decode(skip_special_tokens=True)``
  for parity with the HF path; vLLM's incremental detokenizer is not trusted.
- Token accounting matches ``runner.generate``: prompt tokens + generated
  tokens per row (vLLM has no padding, so both counts are exact; the HF path's
  pad==eos exclusion can differ by ±1 token per row on the final EOS).
- LoRA adapter ids are handed out by a monotone counter and NEVER reused —
  vLLM caches adapters by ``lora_int_id``, so a reused id would silently serve
  stale weights.

All vllm imports live inside methods: the module (and its pure helpers) must
import in the plain env where vllm isn't installed.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Sequence

from transformers import PreTrainedTokenizerBase

from grpo_es.eval.runner import DecodeParams, Generation

if TYPE_CHECKING:  # only for type hints; vllm itself is lazily imported
    from vllm.lora.request import LoRARequest

logger = logging.getLogger(__name__)

# generation_config.json keys that shape HF's sampled decoding and have a
# 1:1 vLLM SamplingParams counterpart. HF `generate(do_sample=True)` merges
# these model-shipped defaults (Qwen ships top_p/top_k); vLLM does not, so we
# forward them explicitly to keep the sampled path in the same regime.
_GEN_CONFIG_SAMPLING_KEYS = ("top_p", "top_k", "min_p")


def sampling_kwargs(
    decode: DecodeParams,
    seed: int,
    *,
    eos_token_id: int,
    model_defaults: dict | None = None,
) -> dict:
    """Pure ``DecodeParams`` -> ``vllm.SamplingParams`` kwargs mapping.

    Mirrors the kwargs ``runner.generate`` hands to HF ``model.generate``
    (runner.py builds them per batch): greedy is temperature 0, sampled decode
    carries the model's shipped sampling defaults, repetition_penalty only when
    it deviates from 1.0, and EOS is an explicit stop id (pad==eos safety).
    """
    kwargs: dict = {
        "max_tokens": decode.max_new,
        "stop_token_ids": [eos_token_id],
        "seed": seed,
    }
    if decode.do_sample:
        kwargs["temperature"] = decode.temperature
        for key, value in (model_defaults or {}).items():
            kwargs[key] = value
    else:
        kwargs["temperature"] = 0.0
    if decode.repetition_penalty != 1.0:
        kwargs["repetition_penalty"] = decode.repetition_penalty
    return kwargs


def _model_sampling_defaults(model_id: str) -> dict:
    """The model's ``generation_config.json`` sampling knobs (top_p/top_k/min_p)
    that HF ``generate`` applies implicitly on the sampled path."""
    from transformers import GenerationConfig

    try:
        gc = GenerationConfig.from_pretrained(model_id)
    except Exception:  # no generation_config.json shipped
        return {}
    out = {}
    for key in _GEN_CONFIG_SAMPLING_KEYS:
        value = getattr(gc, key, None)
        if value is not None:
            out[key] = value
    return out


class VllmEngine:
    """One in-process vLLM engine, shared for a whole run.

    The ES leg's key property: the base model is loaded ONCE and never
    re-synced (ES trains only the LoRA subspace), so per-step traffic is just
    the tiny per-member adapters — see ``methods.es._score_population_vllm``.
    """

    def __init__(
        self,
        model_id: str,
        tok: PreTrainedTokenizerBase,
        *,
        seed: int,
        gpu_memory_utilization: float,
        max_model_len: int,
        enable_lora: bool = False,
        max_loras: int = 16,
        max_lora_rank: int = 16,
        model_impl: str = "vllm",
        enforce_eager: bool = False,
    ) -> None:
        from vllm import LLM

        self.tok = tok
        self._sampling_defaults = _model_sampling_defaults(model_id)
        lora_kwargs: dict = {}
        if enable_lora:
            lora_kwargs = dict(
                enable_lora=True,
                max_loras=max_loras,
                max_lora_rank=max_lora_rank,
            )
        logger.info(
            "vLLM engine: model=%s gmu=%.2f max_model_len=%d lora=%s impl=%s",
            model_id,
            gpu_memory_utilization,
            max_model_len,
            lora_kwargs or "off",
            model_impl,
        )
        self._llm = LLM(
            model=model_id,
            dtype="bfloat16",
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            model_impl=model_impl,
            enforce_eager=enforce_eager,
            **lora_kwargs,
        )
        self._lora_id = 0

    def next_lora_id(self) -> int:
        """Fresh ``lora_int_id`` (vLLM requires >= 1). Monotone for the whole
        engine lifetime — ids are the adapter cache key and must not repeat."""
        self._lora_id += 1
        return self._lora_id

    def generate(
        self,
        prompts: list[str],
        decode: DecodeParams,
        *,
        seeds: Sequence[int] | int = 0,
        lora_requests: "list[LoRARequest] | None" = None,
        progress: bool = False,
    ) -> Generation:
        """One completion per prompt, returned as the same ``Generation``
        the HF path produces (``sequences`` stays None — KL teacher-forcing
        is an HF-only feature by design)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        # datasets>=4 hands eval prompts over as a lazy Column; the tokenizer
        # (unlike the HF path, which only ever sees sliced lists) rejects it.
        prompts = list(prompts)
        if isinstance(seeds, int):
            seeds = [seeds] * len(prompts)
        if len(seeds) != len(prompts):
            raise ValueError(f"{len(seeds)} seeds for {len(prompts)} prompts")
        if lora_requests is not None and len(lora_requests) != len(prompts):
            raise ValueError(
                f"{len(lora_requests)} lora_requests for {len(prompts)} prompts"
            )

        enc = self.tok(prompts, truncation=True, max_length=decode.max_prompt)
        token_prompts = [
            TokensPrompt(prompt_token_ids=ids) for ids in enc["input_ids"]
        ]
        params = [
            SamplingParams(
                **sampling_kwargs(
                    decode,
                    s,
                    eos_token_id=self.tok.eos_token_id,
                    model_defaults=self._sampling_defaults,
                )
            )
            for s in seeds
        ]
        outs = self._llm.generate(
            token_prompts, params, lora_request=lora_requests, use_tqdm=progress
        )

        completions: list[str] = []
        clipped: list[bool] = []
        tokens = 0
        for out in outs:  # vLLM returns outputs in input order
            row = out.outputs[0]
            completions.append(
                self.tok.decode(row.token_ids, skip_special_tokens=True)
            )
            clipped.append(row.finish_reason == "length")
            tokens += len(out.prompt_token_ids) + len(row.token_ids)
        return Generation(completions, clipped, tokens, None)

    def shutdown(self) -> None:
        """Free the engine's VRAM claim. Best-effort — vLLM has no formal
        close; dropping the reference and emptying the cache is the pattern."""
        import gc

        import torch

        del self._llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
