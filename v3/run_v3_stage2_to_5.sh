#!/usr/bin/env bash
set -euo pipefail
cd /content/v3_run
export PYTHONUNBUFFERED=1

echo "=== [2/5] All-Layer bf16 LoRA SFT (5,762 humanized rows, 1 epoch, bs=4x4) $(date) ==="
python3 v3/l4_train_sft_grpo_eval.py --data-dir data/v3 --out-dir out/v3 --stage sft

echo "=== [3/5] Direct Verifier GRPO (anti-slop + safety rewards) $(date) ==="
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
