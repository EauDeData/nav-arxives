#!/usr/bin/env bash
# Serves the navigator with vLLM as an OpenAI-compatible endpoint, on this machine only:
#   scripts/serve_navigator.sh path/to/arxives-navigator-lora-4B [port] [more vLLM options]
# Then start the website; its default settings look for "navigator" on port 8000.
#
#   --enable-lora, --max-lora-rank 128   the adapter has rank 128; vLLM's default limit is 16
#   --limit-mm-per-prompt                one photo per conversation, no video
#   --max-model-len 12288                as in training and in the benchmark
set -euo pipefail
adapter=${1:?folder of the LoRA adapter}
port=${2:-8000}
shift $(($# > 1 ? 2 : 1))
exec vllm serve Qwen/Qwen3-VL-4B-Instruct --host 127.0.0.1 --port "$port" \
    --enable-lora --max-lora-rank 128 --lora-modules "navigator=$adapter" \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' --max-model-len 12288 \
    --gpu-memory-utilization 0.85 "$@"
