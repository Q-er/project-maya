#!/bin/sh
# Starts Maya's OpenAI / Anthropic compatible server with the tuned NemoChonk engine, with the engine switches the
# results in README.md were measured with (RX 6800 XT, 16 GB).
#
# usage: run-server.sh [server.py options]
#   CONFIG   server config (default: server-config.json next to this script; see server-config.example.json)
#   PYTHON   a Python with the server's requirements (default: python3)
#   HOST     listen address (default 127.0.0.1), PORT (default 8080)
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
CONFIG="${CONFIG:-$HERE/server-config.json}"
PYTHON="${PYTHON:-python3}"

export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export NC_MTP_VOCAB="${NC_MTP_VOCAB:-131072}" # MTP draft head over the first 131072 tokens; lossless (exact rejection sampling)
export NC_GRAPHS="${NC_GRAPHS:-1}"           # decode step as a replayed HIP graph: ~10% faster
export NC_CHUNK="${NC_CHUNK:-10240}"         # prompt step size: each step streams every expert once (10K prompt 1390 -> 1940 tok/s)
export NC_HSTAGE="${NC_HSTAGE:-0}"           # host DMA stager for decode misses (~+3 tok/s): off, it can stall the compute stream in serve

cd "$REPO"
exec "$PYTHON" "$REPO/serve/server.py" \
     --engine maya \
     --config "$CONFIG" \
     --host "${HOST:-127.0.0.1}" \
     --port "${PORT:-8080}" \
     "$@"
