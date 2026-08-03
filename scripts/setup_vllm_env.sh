#!/usr/bin/env bash
# Build the OPT-IN vLLM env for --use-vllm runs as a clone of the training
# env. Never install vllm into FoMo-RL itself: vllm re-pins torch and
# transformers, and FoMo-RL is the env of record for the paper's runs.
#
#   ./scripts/setup_vllm_env.sh            # clones FoMo-RL -> FoMo-RL-vllm
#   conda activate FoMo-RL-vllm
#   python scripts/vllm_smoke.py           # M0 gate: models/LoRA/throughput
#
# The generation-path fairness note: vLLM numerics differ from plain HF
# generate — never compare an HF-run seed against a vLLM-run seed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_ENV="${1:-FoMo-RL}"
DST_ENV="${2:-FoMo-RL-vllm}"

conda create -n "$DST_ENV" --clone "$SRC_ENV" -y
conda run -n "$DST_ENV" pip install -r "$ROOT/requirements-vllm.txt"

# Same allocator setting the training drivers use.
echo "Remember: export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

conda run -n "$DST_ENV" python - <<'EOF'
import torch, transformers, trl, vllm
print("ok:", "vllm", vllm.__version__, "| torch", torch.__version__,
      "| transformers", transformers.__version__, "| trl", trl.__version__)
print("cuda:", torch.cuda.is_available(),
      torch.cuda.get_device_capability() if torch.cuda.is_available() else "-")
EOF
