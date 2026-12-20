#!/bin/sh
# usage: run_custom.sh <ids file> <NC_TF rows> <W> <out file>
# This branch's engine with the server's switches and arguments (../run-server.sh, ../server-config.example.json).
#   MODEL  the MXFP4_MOE GGUF (first shard)
#   MTP    the MTP head GGUF
#   EXE    the engine (default: build-hip/maya-nemochonk of this repository)
: "${MODEL:?set MODEL to the MXFP4_MOE GGUF (first shard)}"
: "${MTP:?set MTP to the MTP head GGUF}"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export NC_MTP_VOCAB=131072 NC_GRAPHS=1 NC_CHUNK=10240 NC_HSTAGE=0
rm -f "$4"
cd "$REPO"
NC_TF=$2 NC_TF_W=$3 NC_TF_REF=$4 exec "${EXE:-$REPO/build-hip/maya-nemochonk}" --gpu --model "$MODEL" \
  --mtp "$MTP" --spec 3 --spec-min-p 0.55 --max-context 131072 --reserve-gb 0.25 --ids "@$1" --gen 0
