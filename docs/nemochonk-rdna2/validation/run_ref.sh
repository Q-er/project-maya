#!/bin/sh
# usage: run_ref.sh <ids file> <NC_TF rows> <W> <out file>
# Stock Maya v1.2.28's FP32 CPU reference (nc_ref: weights dequantized to FP32, FP32 math, FP32 K/V and indexer
# cache), the same binary as run_stock.sh. About 10 minutes for a 3K-token text on a 6-core CPU.
#   MODEL      the MXFP4_MOE GGUF (first shard)
#   STOCK_BIN  the stock build's maya-nemochonk
: "${MODEL:?set MODEL to the MXFP4_MOE GGUF (first shard)}"
: "${STOCK_BIN:?set STOCK_BIN to the stock build's maya-nemochonk}"
NC_TF=$2 NC_TF_W=$3 NC_TF_OUT=$4 exec "$STOCK_BIN" --backend cpu --kv f32 --model "$MODEL" \
  --max-context 4096 --tokens "$1" -n 0
