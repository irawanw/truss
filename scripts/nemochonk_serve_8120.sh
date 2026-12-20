#!/usr/bin/env bash
# TRUSS OpenAI-compatible server for PAW-90B (NemoChonk Nano) on one 24 GB card, port 8120. The experts that do not fit in VRAM
# stay in host RAM (~22 GB). GPU: the physical card; N_CTX: context tokens; LIB: the built libtruss.so.
# DRAFTER: the model file itself (its MTP block; the default), a DFlash2 GGUF, or empty for none. USAGE: the expert profile
# (tools/tk-pack/basalt_profile.py) that decides which experts stay on the card.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${NANO_DIR:-$HOME/nemochonk_nano}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1}
MODEL=${MODEL:-$D/data/paw90b-k3.gguf}; DRAFTER=${DRAFTER-$MODEL}
export TRUSS_LIB=${LIB:-$D/build/libtruss.so}
exec "${PYTHON:-python3}" -m server.app \
  --model "$MODEL" --tokenizer "${TOK:-$D/data/paw90b-k3-exl3}/tokenizer.json" \
  ${USAGE:+--expert-usage "$USAGE"} ${DRAFTER:+--mtp "$DRAFTER" --drafts "${DRAFTS:-3}" --draft-min-p "${DRAFT_MIN_P:-0.4}"} --n-ctx "${N_CTX:-262144}" --chunk "${CHUNK:-2048}" --no-output-cap \
  --host 127.0.0.1 --port "${PORT:-8120}" --name paw-90b --log "$D/logs/serve.log"
