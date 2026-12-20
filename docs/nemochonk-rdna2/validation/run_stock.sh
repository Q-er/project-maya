#!/bin/sh
# usage: run_stock.sh <ids file> <NC_TF rows> <W> <out file>
# Stock Maya v1.2.28 (commit 63f431a, built from `git archive`) with stock-v1.2.28-tf-driver.patch applied: only the
# CLI driver gains the teacher-forced mode, the engine is unchanged.
#   MODEL      the MXFP4_MOE GGUF (first shard)
#   STOCK_BIN  the stock build's maya-nemochonk
: "${MODEL:?set MODEL to the MXFP4_MOE GGUF (first shard)}"
: "${STOCK_BIN:?set STOCK_BIN to the stock build's maya-nemochonk}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
NC_TF=$2 NC_TF_W=$3 NC_TF_OUT=$4 exec "$STOCK_BIN" --backend hip --model "$MODEL" \
  --max-context 65536 --reserve-gb 0.25 --tokens "$1" -n 0
