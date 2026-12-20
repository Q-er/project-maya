#!/usr/bin/env python3
"""Compare teacher-forced logits rows of two engines.

usage: cmp.py <ids file> <ref rows (stock)> <test rows> [label]
Rows are raw float32, n_vocab floats each; row r predicts ids[n - nrows + r].
Prints one JSON line: KL(ref || test) stats, top-1 agreement, both engines' NLL/ppl and next-token accuracy
on the real text, and the paired NLL difference with its standard error.
"""
import json
import sys

import numpy as np

NV = 262144


def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))


def main():
    ids_path, a_path, b_path = sys.argv[1:4]
    label = sys.argv[4] if len(sys.argv) > 4 else b_path
    ids = np.array([int(t) for t in open(ids_path).read().replace("\n", ",").split(",") if t.strip()], dtype=np.int64)
    a = np.memmap(a_path, dtype=np.float32, mode="r")
    b = np.memmap(b_path, dtype=np.float32, mode="r")
    if a.size != b.size or a.size % NV:
        sys.exit(f"size mismatch: {a.size} vs {b.size}")
    nr = a.size // NV
    a = a.reshape(nr, NV)
    b = b.reshape(nr, NV)
    tgt = ids[len(ids) - nr:]
    kl, nll_a, nll_b, agree, acc_a, acc_b, identical = [], [], [], [], [], [], 0
    for r0 in range(0, nr, 64):
        la = logsoftmax(np.asarray(a[r0:r0 + 64]))
        lb = logsoftmax(np.asarray(b[r0:r0 + 64]))
        identical += int(sum(np.array_equal(a[r], b[r]) for r in range(r0, min(nr, r0 + 64))))
        pa = np.exp(la)
        kl.extend((pa * (la - lb)).sum(axis=1))
        t = tgt[r0:r0 + 64]
        rows = np.arange(len(t))
        nll_a.extend(-la[rows, t])
        nll_b.extend(-lb[rows, t])
        ta, tb = la.argmax(axis=1), lb.argmax(axis=1)
        agree.extend(ta == tb)
        acc_a.extend(ta == t)
        acc_b.extend(tb == t)
    kl = np.maximum(np.array(kl), 0.0)
    nll_a, nll_b = np.array(nll_a), np.array(nll_b)
    d = nll_b - nll_a
    out = {
        "label": label,
        "rows": nr,
        "identical_rows": identical,
        "kl_mean": float(kl.mean()),
        "kl_median": float(np.median(kl)),
        "kl_p99": float(np.quantile(kl, 0.99)),
        "kl_max": float(kl.max()),
        "top1_agree": float(np.mean(agree)),
        "ppl_ref": float(np.exp(nll_a.mean())),
        "ppl_test": float(np.exp(nll_b.mean())),
        "acc_ref": float(np.mean(acc_a)),
        "acc_test": float(np.mean(acc_b)),
        "dnll_mean": float(d.mean()),
        "dnll_se": float(d.std(ddof=1) / np.sqrt(len(d))),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
