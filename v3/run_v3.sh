#!/usr/bin/env bash
set -euo pipefail
cd /content/v3_run
export PYTHONUNBUFFERED=1

echo "=== [1/5] vLLM Distillation (Qwen3-14B-FP8 + existing DeepSeek/GLM/Kimi/Gemini rows) $(date) ==="
python3 v3/a100_distill_vllm.py --data-dir data/v3 --model Qwen/Qwen3-14B-FP8 --batch-size 128
wc -l data/v3/train_sft.jsonl data/v3/train_sft_expand.jsonl data/v3/train_sft_hard.jsonl data/v3/identity_sft.jsonl

echo "=== [2/5] All-Layer bf16 LoRA SFT $(date) ==="
python3 v3/l4_train_sft_grpo_eval.py --data-dir data/v3 --out-dir out/v3 --stage sft

echo "=== [3/5] Direct Verifier GRPO $(date) ==="
python3 v3/l4_train_sft_grpo_eval.py --data-dir data/v3 --out-dir out/v3 --stage grpo

echo "=== [4/5] Sha256-Locked 500-Row Unseen Eval $(date) ==="
python3 v3/l4_train_sft_grpo_eval.py --data-dir data/v3 --out-dir out/v3 --stage eval

echo "=== [5/5] Build llama.cpp & Export Provenance GGUFs $(date) ==="
if [ ! -d /content/llama.cpp ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
  cmake -B /content/llama.cpp/build /content/llama.cpp -DGGML_CUDA=OFF
  cmake --build /content/llama.cpp/build --target llama-quantize -j 8
fi
python3 v3/l4_train_sft_grpo_eval.py --data-dir data/v3 --out-dir out/v3 --stage gguf --llama-cpp-dir /content/llama.cpp

echo "=== V3_PIPELINE_ALL_DONE $(date) ==="
