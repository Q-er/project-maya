#!/bin/bash
# Both engines against stock's FP32 CPU reference on code_py and prose_de; appends to $WORK/results_ref.jsonl.
# Same variables as batch.sh. The reference takes about 10 minutes per text.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(cd "${WORK:-work}" && pwd)"
PY="${PYTHON:-python3}"
cd "$WORK"
for t in code_py prose_de; do
  T0=$(date +%s); "$HERE/run_ref.sh" "$WORK/$t.ids" 512 128 "$WORK/ref_$t.bin" > ref_$t.log 2>&1
  echo "$t ref exit $? $(( $(date +%s)-T0 ))s $(grep '^tf' ref_$t.log)" >> runs_ref.log
  "$HERE/run_stock.sh" "$WORK/$t.ids" 512 1 "$WORK/refcmp_stock_$t.bin" > refcmp_stock_$t.log 2>&1
  "$HERE/run_custom.sh" "$WORK/$t.ids" 512 1 "$WORK/refcmp_custom_$t.bin" > refcmp_custom_$t.log 2>&1
  for e in stock custom; do
    "$PY" "$HERE/cmp.py" $t.ids ref_$t.bin refcmp_${e}_$t.bin "$t FP32ref vs $e" >> results_ref.jsonl 2>> runs_ref.log
  done
  rm -f ref_$t.bin refcmp_stock_$t.bin refcmp_custom_$t.bin
done
echo done >> runs_ref.log
