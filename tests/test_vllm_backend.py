"""The pure half of the vLLM backend: the DecodeParams -> SamplingParams
mapping, and the guarantee that the module imports in the plain env (all vllm
imports are lazy — the engine itself only runs on real hardware with vllm
installed, exercised by scripts/vllm_smoke.py and the *_vllm.toml smokes)."""

from grpo_es.eval.runner import DecodeParams
from grpo_es.vllm_backend import sampling_kwargs


def test_greedy_maps_to_temperature_zero():
    kw = sampling_kwargs(
        DecodeParams(decode="greedy", max_new=64), seed=5, eos_token_id=2
    )
    assert kw["temperature"] == 0.0
    assert kw["max_tokens"] == 64
    assert kw["stop_token_ids"] == [2]  # explicit EOS stop (pad==eos safety)
    assert kw["seed"] == 5
    assert "repetition_penalty" not in kw  # 1.0 default stays absent, like HF


def test_greedy_ignores_model_sampling_defaults():
    # top_p/top_k shape nothing at temperature 0; forwarding them would only
    # invite version-dependent SamplingParams validation quirks.
    kw = sampling_kwargs(
        DecodeParams(decode="greedy", max_new=8),
        seed=0,
        eos_token_id=2,
        model_defaults={"top_p": 0.9, "top_k": 20},
    )
    assert "top_p" not in kw and "top_k" not in kw


def test_sampled_carries_temperature_and_model_defaults():
    # HF generate(do_sample=True) implicitly merges generation_config.json
    # (Qwen ships top_p/top_k); the vLLM path forwards them explicitly.
    kw = sampling_kwargs(
        DecodeParams(decode="sample", temperature=0.8, max_new=32),
        seed=1,
        eos_token_id=2,
        model_defaults={"top_p": 0.9, "top_k": 20},
    )
    assert kw["temperature"] == 0.8
    assert kw["top_p"] == 0.9
    assert kw["top_k"] == 20


def test_repetition_penalty_forwarded_only_when_set():
    on = sampling_kwargs(
        DecodeParams(decode="greedy", repetition_penalty=1.3, max_new=8),
        seed=0,
        eos_token_id=2,
    )
    assert on["repetition_penalty"] == 1.3
