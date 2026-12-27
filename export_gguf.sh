#!/bin/bash
# تصدير الموديل المدرب إلى GGUF وقياس الحجم النهائي
set -e
MERGED=${1:-./merged}
OUT=${2:-./muslim-qwen3-0.6b}
QUANT=${3:-Q6_K}
cd "$(dirname "$0")"
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip -q install -r llama.cpp/requirements.txt
python llama.cpp/convert_hf_to_gguf.py "$MERGED" --outfile "${OUT}-f16.gguf" --outtype f16
ls -lh "${OUT}-f16.gguf"
[ -f llama.cpp/build/bin/llama-quantize ] || (cd llama.cpp && cmake -B build -DGGML_NATIVE=OFF && cmake --build build -j --target llama-quantize)
llama.cpp/build/bin/llama-quantize "${OUT}-f16.gguf" "${OUT}-${QUANT}.gguf" "$QUANT"
ls -lh "${OUT}-${QUANT}.gguf"
