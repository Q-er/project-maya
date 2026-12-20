import json, sys
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]
print(f"{'label':34s} {'rows':>4s} {'KLmean':>8s} {'KLmed':>8s} {'KLp99':>7s} {'KLmax':>7s} {'top1':>6s} {'ppl_ref':>8s} {'ppl_tst':>8s} {'acc_r':>6s} {'acc_t':>6s} {'dNLL':>8s} {'se':>7s}")
for r in rows:
    print(f"{r['label']:34s} {r['rows']:4d} {r['kl_mean']:8.5f} {r['kl_median']:8.1e} {r['kl_p99']:7.4f} {r['kl_max']:7.4f} {r['top1_agree']*100:5.1f}% {r['ppl_ref']:8.4f} {r['ppl_test']:8.4f} {r['acc_ref']*100:5.1f}% {r['acc_test']*100:5.1f}% {r['dnll_mean']:+8.4f} {r['dnll_se']:7.4f}")
