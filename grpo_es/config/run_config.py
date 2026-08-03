"""RunConfig: one run = one config = one grid cell.

Every knob lives here and maps 1:1 onto a CLI flag — no module-level constants
to hand-edit between runs. ``save()`` stamps the git commit so an output
directory is always traceable to the code that produced it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # Python 3.10 backport
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from grpo_es.models import resolve_model_alias

KNOWN_METHODS = ("grpo", "es")
# ifeval/ifbench are hub-backed (need .venv-prime, see README).
KNOWN_TASKS = ("toy", "countdown", "gsm8k", "mmlu_pro", "ifeval", "ifbench")

DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"


def task_arg(value: str) -> str:
    """``--task`` validator: a built-in name, or ``env:<owner>/<env>`` for a
    PrimeIntellect hub environment (registered lazily, needs .venv-prime)."""
    if value in KNOWN_TASKS or value.startswith("env:"):
        return value
    raise argparse.ArgumentTypeError(
        f"unknown task {value!r}; choose from {KNOWN_TASKS} or "
        f"'env:<owner>/<env>' (PrimeIntellect hub — see README)"
    )


@dataclass
class RunConfig:
    # What to run.
    method: str = "grpo"
    task: str = "toy"
    model: str = DEFAULT_MODEL

    # Data & reproducibility. `seed` drives the optimizer (trainer init,
    # sampling); `data_seed` drives the train-slice shuffle and stays pinned,
    # so a seed sweep trains every run on the same rows.
    seed: int = 0
    data_seed: int = 0
    max_samples: int | None = 100
    output_dir: str = "outputs/grpo"
    git_commit: str | None = None  # auto-filled by save()

    # Rollouts.
    num_generations: int = 8
    max_prompt_length: int = 512
    max_completion_length: int = 512
    temperature: float = 1.0
    repetition_penalty: float = 1.0
    # Wrap each prompt in the model's chat template (user turn + generation
    # prompt) before generation. Instruct models were tuned to see that turn
    # structure; feeding them the bare instruction string drops them out of
    # distribution (empty/EOS completions, off-topic document continuation).
    # "auto" applies it iff the tokenizer ships a chat template (instruct models
    # do, most base models don't); "on"/"off" force it. Applied identically in
    # both legs and eval — the train==eval invariant — and only changes the
    # model input, never the raw response the rubric grades.
    chat_template: str = "auto"

    # Optimization.
    learning_rate: float = 2e-5
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = True
    beta: float = 0.04  # KL-to-base coefficient in the GRPO objective

    # Rewards. Weights are [task, format]; format stays below the task reward
    # so the scaffold never dominates the signal.
    use_format_reward: bool = True
    reward_weights: list[float] = field(default_factory=lambda: [1.0, 0.5])

    # Adapters.
    use_peft: bool = True
    lora_r: int = 16
    lora_alpha: int = 32

    # ES leg (--method es). Shares seed/max_samples/temperature/
    # max_completion_length/lora_* with the GRPO knobs above; `es_lr` stays
    # separate from `learning_rate` because a rank-utility step size is not
    # comparable to an Adam learning rate.
    es_population: int = 32  # antithetic pairs -> 2N generations per step
    # sigma/trust_region default to -1 = auto-scale to the adapter geometry
    # (see resolve_es_scale): a fixed sigma's per-member noise norm sigma*sqrt(P)
    # grows with the LoRA parameter count, so a constant that suits a 135M LoRA
    # scrambles a 1.2B one. Auto keeps the noise a fixed fraction of init_norm.
    es_sigma: float = -1.0  # perturbation scale; -1 = es_noise_ratio*init_norm/sqrt(P)
    es_noise_ratio: float = 0.2  # auto-sigma target: ||sigma*eps|| / init_norm
    es_lr: float = 0.05
    es_steps: int = 200  # ES iterations (ES has no epoch notion)
    es_eval_batch: int = 8  # prompts scored per member per step
    es_greedy_fitness: bool = False  # greedy instead of temperature-matched sampling
    es_fixed_batch: bool = False  # score every step on the SAME prompts (comparable
    # fitness across steps + consistent gradient direction); default off = resample
    es_member_batch: int = 8  # members per batched generate call (VRAM lever)
    es_init_adapter: str | None = None  # warm-start adapter; its run's tokens get charged
    es_trust_region: float = -1.0  # cap on ||theta-theta_init||_2; -1 = auto, 0 = off
    es_trust_ratio: float = 0.25  # auto-trust target: R / init_norm
    es_subspace_dim: int = 0  # >0 = confine the ES search to a fixed random k-dim
    # subspace (intrinsic-dimension trick): fights the √(d/N) gradient-direction error
    es_freeze_a: bool = False  # perturb/update only LoRA B (A stays at init) — halves d
    es_shuffle_fitness: bool = False  # DIAGNOSTIC null control: permute the per-step
    # antithetic advantages across noise vectors — same step magnitude, random
    # direction (severs fitness->direction). Isolates whether selection, not mere
    # same-norm movement, drives any held-out gain. Never use for a real run.

    # vLLM backend (opt-in, default OFF — plain HF generate is the path of
    # record; the paper's numbers were produced without an inference engine and
    # vLLM's kernels shift generation numerics, so never compare an HF-run seed
    # against a vLLM-run seed). GRPO routes through TRL's native vllm support;
    # ES swaps the grouped-bmm population hook for vLLM multi-LoRA serving
    # (each member materialized as a real PEFT adapter). Needs the vllm env —
    # see requirements-vllm.txt / scripts/setup_vllm_env.sh.
    use_vllm: bool = False  # route rollout generation through vLLM
    vllm_mode: str = "colocate"  # "colocate" (in-process) | "server" (GRPO leg only)
    vllm_gpu_memory_utilization: float = -1.0  # -1 = auto: 0.3 (GRPO), 0.85 (ES)
    vllm_max_model_len: int = 0  # 0 = auto: max_prompt_length + max_completion_length
    vllm_model_impl: str = "vllm"  # "vllm" | "transformers" (arch-support escape hatch)
    vllm_enforce_eager: bool = False  # skip CUDA graphs (debug/VRAM escape hatch)
    vllm_enable_sleep_mode: bool = False  # GRPO colocate: sleep engine during backward
    es_vllm_max_loras: int = 16  # ES: adapter slots = members per submission wave
    es_vllm_scratch: str = ""  # ES: adapter scratch dir; "" = /dev/shm (fallback output_dir)

    # Logging.
    verbose: bool = False
    logging_steps: int = 1
    save_steps: int = 50
    use_trackio: bool = False
    trackio_space_id: str | None = None
    inspect_dump: bool = True  # write per-completion rollouts for inspect_run.py (--no-inspect-dump to skip)
    inspect_every: int = 1  # dump every Nth optimizer/ES step
    inspect_max_prompts: int = 3  # prompts sampled per dumped step (>1 so one bad prompt isn't mistaken for the whole batch)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        if self.git_commit is None:
            self.git_commit = _current_git_commit()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")


def resolve_vllm_defaults(cfg: RunConfig) -> None:
    """Resolve the vLLM auto sentinels in place; no-op when ``use_vllm`` is off.

    Runs at the top of each method leg (before the config is saved) so
    ``run_config.json`` records the real numbers, not the sentinels — the same
    contract as ``resolve_es_scale``. Fails fast with a pointer at the setup
    script when vllm isn't installed, instead of an ImportError mid-startup.
    """
    if not cfg.use_vllm:
        return
    import importlib.util

    if importlib.util.find_spec("vllm") is None:
        raise RuntimeError(
            "--use-vllm needs the vllm package, which is not installed in this "
            "environment. Use the vLLM env (scripts/setup_vllm_env.sh, "
            "requirements-vllm.txt) or drop --use-vllm for the plain HF path."
        )
    if cfg.vllm_gpu_memory_utilization < 0:
        # GRPO colocate shares the card with the TRL trainer (TRL's own
        # default); the ES leg keeps its HF model on CPU, so the engine can
        # claim most of the card for KV cache.
        cfg.vllm_gpu_memory_utilization = 0.3 if cfg.method == "grpo" else 0.85
    if cfg.vllm_max_model_len <= 0:
        cfg.vllm_max_model_len = cfg.max_prompt_length + cfg.max_completion_length


def _current_git_commit() -> str | None:
    """Best-effort short HEAD hash, marked ``+dirty`` on uncommitted edits."""

    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()

    try:
        head = _git("rev-parse", "--short", "HEAD")
        return f"{head}+dirty" if _git("status", "--porcelain") else head
    except Exception:
        return None


# Flags that don't map straight onto a field: the store_true inversions and
# one rename. Every other flag uses its field name as the argparse dest, so a
# new plain knob is one dataclass field + one add_argument — no third site to
# keep in sync (and no way to silently drop a flag by forgetting one).
_INVERTED_FLAGS = {
    "no_gradient_checkpointing": "gradient_checkpointing",
    "no_format_reward": "use_format_reward",
    "no_peft": "use_peft",
    "no_inspect_dump": "inspect_dump",
}
_RENAMED_FLAGS = {"trackio": "use_trackio"}


def _build_parser() -> argparse.ArgumentParser:
    d = RunConfig()
    p = argparse.ArgumentParser(
        description="Fine-tune a small LM on a verifiable task (GRPO or ES)."
    )
    p.add_argument(
        "--config",
        metavar="PATH",
        help="TOML file of defaults (e.g. configs/smoke_grpo.toml); keys are "
        "config field names. Explicit flags override it.",
    )

    # SUPPRESS defaults so an unset flag stays absent from the namespace —
    # that's what lets parse_args layer file config under explicit flags
    # without a per-field "was it passed?" sentinel.
    def opt(*names: str, default, **kwargs) -> None:
        help_text = kwargs.pop("help", "")
        kwargs["help"] = f"{help_text} (default: {default})".strip()
        p.add_argument(*names, default=argparse.SUPPRESS, **kwargs)

    def flag(*names: str, **kwargs) -> None:
        p.add_argument(*names, action="store_true", default=argparse.SUPPRESS, **kwargs)

    opt("--method", default=d.method, choices=KNOWN_METHODS)
    opt(
        "--task",
        default=d.task,
        type=task_arg,
        help=f"one of {KNOWN_TASKS} or env:<owner>/<env>",
    )
    opt(
        "--model",
        default=d.model,
        help="HF repo id, local path, or a short alias from grpo_es.models "
        "(e.g. smollm2-360m, qwen3.5-0.8b, lfm2.5-1.2b)",
    )

    opt("--seed", default=d.seed, type=int, help="optimizer seed (sweep this)")
    opt(
        "--data-seed",
        default=d.data_seed,
        type=int,
        help="train-slice shuffle seed (keep pinned across a seed sweep)",
    )
    opt("--max-samples", default=d.max_samples, type=int)
    opt("--output-dir", default=d.output_dir)

    opt("--num-generations", default=d.num_generations, type=int)
    opt("--max-prompt-length", default=d.max_prompt_length, type=int)
    opt("--max-completion-length", default=d.max_completion_length, type=int)
    opt("--temperature", default=d.temperature, type=float)
    opt("--repetition-penalty", default=d.repetition_penalty, type=float)
    opt(
        "--chat-template",
        default=d.chat_template,
        choices=("auto", "on", "off"),
        help="wrap prompts in the model's chat template; auto = on iff the "
        "tokenizer ships one (instruct models do)",
    )

    opt("--learning-rate", default=d.learning_rate, type=float)
    opt("--num-train-epochs", default=d.num_train_epochs, type=float)
    opt("--per-device-train-batch-size", default=d.per_device_train_batch_size, type=int)
    opt("--gradient-accumulation-steps", default=d.gradient_accumulation_steps, type=int)
    flag("--no-gradient-checkpointing")
    opt("--beta", default=d.beta, type=float)

    flag("--no-format-reward")
    opt(
        "--reward-weights",
        default=d.reward_weights,
        type=float,
        nargs="+",
        metavar="W",
        help="per-reward weights, order [task, format]",
    )

    flag("--no-peft", help="full fine-tune instead of LoRA")
    opt("--lora-r", default=d.lora_r, type=int)
    opt("--lora-alpha", default=d.lora_alpha, type=int)

    opt(
        "--es-population",
        default=d.es_population,
        type=int,
        help="antithetic pairs per ES step (2N generations)",
    )
    opt(
        "--es-sigma",
        default=d.es_sigma,
        type=float,
        help="perturbation scale in the LoRA subspace; -1 auto-scales to "
        "es_noise_ratio * init_norm / sqrt(num_params)",
    )
    opt(
        "--es-noise-ratio",
        default=d.es_noise_ratio,
        type=float,
        help="auto-sigma target: per-member noise norm as a fraction of init_norm",
    )
    opt("--es-lr", default=d.es_lr, type=float)
    opt("--es-steps", default=d.es_steps, type=int)
    opt(
        "--es-eval-batch",
        default=d.es_eval_batch,
        type=int,
        help="prompts scored per member per ES step",
    )
    flag("--es-greedy-fitness", help="greedy fitness decoding (low-variance ablation)")
    flag(
        "--es-fixed-batch",
        help="score every ES step on the same eval prompts (comparable fitness "
        "across steps; off = resample a fresh mini-batch each step)",
    )
    opt(
        "--es-member-batch",
        default=d.es_member_batch,
        type=int,
        help="population members per batched generate call (VRAM lever)",
    )
    opt(
        "--es-init-adapter",
        default=d.es_init_adapter,
        metavar="CKPT",
        help="warm-start the ES master from a trained adapter; that run's "
        "tokens are charged to this run's budget",
    )
    opt(
        "--es-trust-region",
        default=d.es_trust_region,
        type=float,
        metavar="R",
        help="project ||theta - theta_init||_2 back to R after each step; "
        "-1 auto-scales to es_trust_ratio * init_norm, 0 = off",
    )
    opt(
        "--es-trust-ratio",
        default=d.es_trust_ratio,
        type=float,
        help="auto-trust target: trust-region radius R as a fraction of init_norm",
    )
    opt(
        "--es-subspace-dim",
        default=d.es_subspace_dim,
        type=int,
        metavar="K",
        help="confine the ES search to a fixed random K-dim subspace (0 = off, "
        "full-dim). The intrinsic-dimension fix for the √(d/N) direction error",
    )
    flag(
        "--es-freeze-a",
        help="perturb/update only LoRA B; freeze A at init (halves the search dim)",
    )
    flag(
        "--es-shuffle-fitness",
        help="DIAGNOSTIC null control: permute each step's antithetic advantages "
        "across noise vectors (same step magnitude, random direction) to test "
        "whether ES selection, not mere same-norm movement, drives any gain",
    )

    flag(
        "--use-vllm",
        help="route rollout generation through vLLM (opt-in; HF generate is the "
        "path of record — vLLM numerics are NOT comparable to HF-run seeds)",
    )
    opt("--vllm-mode", default=d.vllm_mode, choices=("colocate", "server"))
    opt(
        "--vllm-gpu-memory-utilization",
        default=d.vllm_gpu_memory_utilization,
        type=float,
        help="fraction of VRAM the vLLM engine claims; -1 auto: 0.3 (GRPO), 0.85 (ES)",
    )
    opt(
        "--vllm-max-model-len",
        default=d.vllm_max_model_len,
        type=int,
        help="engine context length; 0 auto: max_prompt_length + max_completion_length",
    )
    opt(
        "--vllm-model-impl",
        default=d.vllm_model_impl,
        choices=("vllm", "transformers"),
        help="vLLM model implementation; 'transformers' is the arch-support escape hatch",
    )
    flag("--vllm-enforce-eager", help="disable CUDA graphs in the vLLM engine")
    flag(
        "--vllm-enable-sleep-mode",
        help="GRPO colocate: sleep the vLLM engine during the train phase",
    )
    opt(
        "--es-vllm-max-loras",
        default=d.es_vllm_max_loras,
        type=int,
        help="ES: member adapters per vLLM submission wave (replaces "
        "es_member_batch as the throughput lever under vLLM)",
    )
    opt(
        "--es-vllm-scratch",
        default=d.es_vllm_scratch,
        help="ES: dir for materialized member adapters; '' = /dev/shm "
        "(fallback <output_dir>/.vllm_adapters)",
    )

    flag("-v", "--verbose")
    opt("--logging-steps", default=d.logging_steps, type=int)
    opt("--save-steps", default=d.save_steps, type=int)
    flag("--trackio", help="log metrics to trackio")
    opt("--trackio-space-id", default=d.trackio_space_id)
    flag(
        "--no-inspect-dump",
        help="skip the per-completion rollout dump to <output_dir>/inspect.jsonl "
        "(on by default; feeds the inspect_run.py live viewer)",
    )
    opt("--inspect-every", default=d.inspect_every, type=int)
    opt("--inspect-max-prompts", default=d.inspect_max_prompts, type=int)
    return p


def _load_config_file(path: Path) -> dict:
    """Read a TOML defaults file; its keys are ``RunConfig`` field names."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    known = {f.name for f in fields(RunConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(
            f"unknown config keys in {path}: {sorted(unknown)}; "
            f"known: {sorted(known)}"
        )
    return data


def _cli_overrides(a: argparse.Namespace) -> dict:
    """The flags actually passed, mapped onto field names (inversions handled)."""
    out: dict = {}
    for key, value in vars(a).items():
        if key == "config":
            continue
        if key in _INVERTED_FLAGS:
            out[_INVERTED_FLAGS[key]] = not value  # store_true → field is its negation
        elif key in _RENAMED_FLAGS:
            out[_RENAMED_FLAGS[key]] = value
        else:
            out[key] = value
    return out


def parse_args(argv: list[str] | None = None) -> RunConfig:
    a = _build_parser().parse_args(argv)
    # Precedence: dataclass defaults < TOML config file < explicit CLI flags.
    values: dict = {}
    if getattr(a, "config", None):
        values.update(_load_config_file(Path(a.config)))
    values.update(_cli_overrides(a))
    cfg = RunConfig(**values)
    # Resolve here, after the TOML/CLI merge, so run_config.json always
    # records the canonical repo id — never an alias.
    cfg.model = resolve_model_alias(cfg.model)
    return cfg
