#!/bin/bash
# Per text: stock W1 (the reference), stock W4 (stock's own verify-window path), custom W1 and custom W4; each is
# compared to stock W1 and appended to $WORK/results.jsonl. Needs MODEL, MTP and STOCK_BIN (see run_*.sh) and the
# token id files in $WORK (make_ids.py). Logits rows take 1 MiB each; the test rows are deleted after comparing.
#   WORK    working directory (default: ./work)
#   PYTHON  a Python with numpy (default: python3)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(cd "${WORK:-work}" && pwd)"
PY="${PYTHON:-python3}"
cd "$WORK"
for spec in code_py:512 code_cpp:512 prose_en:512 prose_de:512 prose_zh:512 long16k:512 long48k:256; do
  t=${spec%%:*}; n=${spec##*:}
  if [ ! -s stock_$t.bin ]; then
    T0=$(date +%s); "$HERE/run_stock.sh" "$WORK/$t.ids" $n 1 "$WORK/stock_$t.bin" > stock_$t.log 2>&1
    echo "$t stock_W1 exit $? $(( $(date +%s)-T0 ))s $(grep '^tf' stock_$t.log)" >> runs.log
  fi
  for cfg in stock:4 custom:1 custom:4; do
    e=${cfg%%:*}; w=${cfg##*:}; f="$WORK/${e}W${w}_$t.bin"
    T0=$(date +%s); "$HERE/run_$e.sh" "$WORK/$t.ids" $n $w "$f" > ${e}W${w}_$t.log 2>&1
    echo "$t ${e}_W$w exit $? $(( $(date +%s)-T0 ))s $(grep '^tf' ${e}W${w}_$t.log)" >> runs.log
    "$PY" "$HERE/cmp.py" $t.ids stock_$t.bin "$f" "$t ${e}_W$w" >> results.jsonl 2>> runs.log
    rm -f "$f"
  done
done
echo done >> runs.log
