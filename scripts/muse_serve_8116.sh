#!/usr/bin/env bash
# TRUSS OpenAI-compatible server for Muse Glimmer 1.5 30B + its DFlash2 drafter on one 24 GB card, port 8116.
# PACK: 2.5 / 3 / 3.5 / 4 bits per weight; GPU: the physical card; N_CTX: context tokens. LIB: the built libtruss.so.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${MUSE_DIR:-$HOME/muse_glimmer_15}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-2}
export TRUSS_LIB=${LIB:-$D/build/libtruss.so}
exec "${PYTHON:-python3}" -m server.app \
  --model "$D/data/gguf/muse-glimmer-x32-${PACK:-4}.gguf" --tokenizer "$D/data/tok/tokenizer.json" \
  --mtp "$D/data/gguf/muse-glimmer-dflash2-q8.gguf" --drafts 15 \
  --n-ctx "${N_CTX:-262144}" --chunk 2048 \
  --host 127.0.0.1 --port "${PORT:-8116}" --name muse-glimmer --log "$D/logs/serve.log"
