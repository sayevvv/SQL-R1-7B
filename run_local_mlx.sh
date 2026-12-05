#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADAPTER_DIR="${ROOT_DIR}/outputs/adapters/grpo_v2_mlx"
MODEL_ID="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"

if [[ ! -x "${ROOT_DIR}/.venv-mlx/bin/mlx_lm.server" ]]; then
  echo "Error: .venv-mlx not found. Install with: uv venv .venv-mlx && uv pip install --python .venv-mlx/bin/python mlx-lm"
  exit 1
fi
if [[ ! -f "${ADAPTER_DIR}/adapters.safetensors" ]]; then
  echo "Error: MLX adapter not found at ${ADAPTER_DIR}"
  exit 1
fi

echo "Starting SQL-R1-7B (GRPO v2 LoRA) MLX server on http://127.0.0.1:8089/v1 ..."
"${ROOT_DIR}/.venv-mlx/bin/mlx_lm.server" \
  --model "${MODEL_ID}" \
  --adapter-path "${ADAPTER_DIR}" \
  --host 127.0.0.1 \
  --port 8089 \
  --max-tokens 768 \
  --temp 0.0 &
MLX_PID=$!

cleanup() {
  echo ""
  echo "Shutting down MLX server (PID ${MLX_PID})..."
  kill "${MLX_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 3
echo "Starting SQL-R1-7B Gradio Studio on http://127.0.0.1:7860 ..."
SQL_R1_BACKEND=mlx \
SQL_R1_COMPARE=0 \
SQL_R1_BASE_URL="http://127.0.0.1:8089/v1" \
SQL_R1_BASE_MODEL="${MODEL_ID}" \
SQL_R1_GRPO_MODEL="default_model" \
GRADIO_SERVER_NAME="127.0.0.1" \
GRADIO_SERVER_PORT="7860" \
"${ROOT_DIR}/.venv/bin/python" "${ROOT_DIR}/app/demo.py"
