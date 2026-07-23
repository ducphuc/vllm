#!/usr/bin/env bash
# Reproducibility reference derived from the recorded validation commands.
# It is not guaranteed to run unchanged on another host. Supply exact binaries,
# model snapshots, cache roots, and helper paths for the target installation.
set -euo pipefail

BASE_VLLM_BIN="${BASE_VLLM_BIN:?set the exact-base vllm executable}"
HEAD_VLLM_BIN="${HEAD_VLLM_BIN:?set the exact-head vllm executable}"
PYTHON_BIN="${PYTHON_BIN:?set the exact-head Python executable}"
MODEL_DIR="${MODEL_DIR:?set the Unsloth snapshot directory}"
MODELOPT_MODEL_DIR="${MODELOPT_MODEL_DIR:?set the NVIDIA ModelOpt snapshot directory}"
MODEL_STORE_ROOT="${MODEL_STORE_ROOT:?set the offline Hugging Face storage root}"
VALIDATION_CACHE_ROOT="${VALIDATION_CACHE_ROOT:?set a version-specific cache root}"
EVIDENCE_ROOT="${EVIDENCE_ROOT:?set an output directory}"
MATCHED_BENCHMARK_PY="${MATCHED_BENCHMARK_PY:?set the recorded benchmark helper path}"
API_URL="${API_URL:-http://127.0.0.1:8000}"
API_KEY="${API_KEY:-}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.3}"
export HF_HOME="${MODEL_STORE_ROOT}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,P2P,SHM,COLL
unset PYTHONPATH
unset TORCH_CUDA_ARCH_LIST
unset CUTE_DSL_ARCH
unset FLASHINFER_CUDA_ARCH_LIST
unset FLASHINFER_FORCE_SM
unset VLLM_USE_FLASHINFER_SAMPLER

curl_args=(--fail-with-body --silent --show-error)
if [[ -n "${API_KEY}" ]]; then
  curl_args+=(-H "Authorization: Bearer ${API_KEY}")
fi

configure_cache() {
  local arm="$1"
  local arm_cache="${VALIDATION_CACHE_ROOT}/${arm}"
  export VLLM_CACHE_ROOT="${arm_cache}/vllm"
  export FLASHINFER_WORKSPACE_BASE="${arm_cache}/flashinfer"
  export CUDA_CACHE_PATH="${arm_cache}/cuda"
  export TORCH_EXTENSIONS_DIR="${arm_cache}/torch-extensions"
  export TORCHINDUCTOR_CACHE_DIR="${arm_cache}/torchinductor"
  export TRITON_CACHE_DIR="${arm_cache}/triton"
  mkdir -p \
    "${VLLM_CACHE_ROOT}" \
    "${FLASHINFER_WORKSPACE_BASE}" \
    "${CUDA_CACHE_PATH}" \
    "${TORCH_EXTENSIONS_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TRITON_CACHE_DIR}"
}

serve() {
  local vllm_bin="$1"
  local model_dir="$2"
  local served_name="$3"
  local moe_backend="$4"
  shift 4
  exec "${vllm_bin}" serve "${model_dir}" \
    --served-model-name "${served_name}" \
    --tensor-parallel-size 2 \
    --kv-cache-dtype fp8 \
    --attention-backend auto \
    --moe-backend "${moe_backend}" \
    --linear-backend auto \
    --max-model-len 262144 \
    --max-num-seqs 3 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.92 \
    --enable-chunked-prefill \
    --async-scheduling \
    --enable-prefix-caching \
    --language-model-only \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --enable-auto-tool-choice \
    "$@"
}

health() {
  curl "${curl_args[@]}" "${API_URL}/health"
}

exact_nonstream() {
  curl "${curl_args[@]}" \
    -H "Content-Type: application/json" \
    "${API_URL}/v1/responses" \
    --data @- <<'JSON'
{
  "model": "qwen3.6-35b-a3b-nvfp4",
  "input": "Just output exactly: Understood",
  "reasoning": {"effort": "none"},
  "max_output_tokens": 1024,
  "stream": false
}
JSON
}

forced_tool_stream() {
  curl -N "${curl_args[@]}" \
    -H "Content-Type: application/json" \
    "${API_URL}/v1/responses" \
    --data @- <<'JSON'
{
  "model": "qwen3.6-35b-a3b-nvfp4",
  "input": "Get the current weather in Phoenix, Arizona.",
  "reasoning": {"effort": "none"},
  "tools": [{
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a location.",
    "parameters": {
      "type": "object",
      "properties": {"location": {"type": "string"}},
      "required": ["location"],
      "additionalProperties": false
    }
  }],
  "tool_choice": {"type": "function", "name": "get_weather"},
  "max_output_tokens": 4096,
  "stream": true
}
JSON
}

automatic_tool_nonstream() {
  curl "${curl_args[@]}" \
    -H "Content-Type: application/json" \
    "${API_URL}/v1/responses" \
    --data @- <<'JSON'
{
  "model": "qwen3.6-35b-a3b-nvfp4",
  "input": "Use the weather tool to get the current weather in Phoenix, Arizona. Do not answer from memory.",
  "reasoning": {"effort": "low"},
  "tools": [{
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a location.",
    "parameters": {
      "type": "object",
      "properties": {"location": {"type": "string"}},
      "required": ["location"],
      "additionalProperties": false
    }
  }],
  "tool_choice": "auto",
  "max_output_tokens": 8192,
  "stream": false
}
JSON
}

benchmark() {
  local backend_label="$1"
  "${PYTHON_BIN}" "${MATCHED_BENCHMARK_PY}" \
    "${backend_label}" "${EVIDENCE_ROOT}/benchmark-${backend_label}"
}

sample_memory() {
  nvidia-smi \
    --query-gpu=timestamp,index,memory.used,memory.free,memory.total \
    --format=csv,noheader,nounits \
    --loop-ms=350
}

sleep_wake_cycle() {
  curl "${curl_args[@]}" -X POST "${API_URL}/sleep?level=1&mode=abort"
  curl "${curl_args[@]}" "${API_URL}/is_sleeping"
  curl "${curl_args[@]}" -X POST "${API_URL}/wake_up"
  curl "${curl_args[@]}" "${API_URL}/is_sleeping"
}

case "${1:-help}" in
  server-base)
    configure_cache base-1a659a0c3
    serve "${BASE_VLLM_BIN}" "${MODEL_DIR}" \
      qwen3.6-35b-a3b-nvfp4 flashinfer_b12x
    ;;
  server-head-b12x)
    configure_cache head-78388ad4a-b12x
    serve "${HEAD_VLLM_BIN}" "${MODEL_DIR}" \
      qwen3.6-35b-a3b-nvfp4 flashinfer_b12x
    ;;
  server-head-cutlass)
    configure_cache head-78388ad4a-cutlass
    serve "${HEAD_VLLM_BIN}" "${MODEL_DIR}" \
      qwen3.6-35b-a3b-nvfp4 auto
    ;;
  server-head-sleep)
    configure_cache head-78388ad4a-sleep
    export VLLM_SERVER_DEV_MODE=1
    serve "${HEAD_VLLM_BIN}" "${MODEL_DIR}" \
      qwen3.6-35b-a3b-nvfp4 flashinfer_b12x --enable-sleep-mode
    ;;
  server-modelopt)
    configure_cache head-78388ad4a-modelopt
    serve "${HEAD_VLLM_BIN}" "${MODELOPT_MODEL_DIR}" \
      nvidia-qwen3.6-35b-a3b-nvfp4 flashinfer_b12x
    ;;
  health) health ;;
  exact) exact_nonstream ;;
  forced-tool-stream) forced_tool_stream ;;
  auto-tool) automatic_tool_nonstream ;;
  benchmark-b12x) benchmark flashinfer_b12x ;;
  benchmark-cutlass) benchmark flashinfer_cutlass ;;
  memory) sample_memory ;;
  sleep-wake) sleep_wake_cycle ;;
  *)
    printf '%s\n' \
      "Use one server arm at a time, wait for health, run its requests, and" \
      "shut it down cleanly before starting the next arm."
    ;;
esac

# NOT EXECUTED — model does not fit one 16 GiB GPU per DP rank:
# A TP=1/DP=2 topology would require a complete ~30 GiB replica on each GPU.
