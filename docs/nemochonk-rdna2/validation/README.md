# Quality validation: this branch vs stock Maya v1.2.28 (2026-12-20)

Question: does the tuned engine predict text worse than the stock engine?

## Method

- **Stock:** the Maya v1.2.28 release, commit `63f431a`, built clean from `git archive`. Only the CLI driver gains a
  teacher-forced mode ([stock-v1.2.28-tf-driver.patch](stock-v1.2.28-tf-driver.patch)); the engine is untouched.
  `--backend hip`, defaults otherwise.
- **FP32 reference:** the same stock binary with `--backend cpu --kv f32` (nc_ref: weights dequantized to FP32, FP32
  math, FP32 K/V and indexer cache).
- **Custom:** this branch's engine with the server's switches and arguments ([run_custom.sh](run_custom.sh)).
- Same GGUF (MXFP4_MOE), same token ids. Teacher-forced: the prompt is read, then the last N tokens go through the
  decode path (W=1) or 4-token verify windows (W=4); every row's full logits are compared ([cmp.py](cmp.py)): KL
  divergence, top-1 agreement, perplexity and the paired NLL difference on the real text.
- Texts ([make_ids.py](make_ids.py), all from public open-source repositories): Python and C++ code, English, German
  and Chinese prose (3072 tokens, the last 512 scored), 16K and 48K context (the last 512 / 256 scored). 3328 scored
  tokens in all.

## Results

Custom vs stock (reference = stock W1), pooled over 3328 tokens: mean KL 0.0016, top-1 agreement 98.7%, NLL
difference +0.0004 +- 0.0012 (95% CI -0.0020 .. +0.0028; ppl 2.3252 stock vs 2.3262 custom): no measurable
difference. Long context (sparse attention, chunked prompt reading): KL 0.00034 at 16K and 0.00033 at 48K, about
stock's own run-to-run variation (0.00020 / 0.00029, measured separately; stock places experts on GPU or CPU by cache
history).

| Text | KL custom vs stock | top-1 | ppl stock | ppl custom |
| --- | --- | --- | --- | --- |
| code_py | 0.00098 | 98.8% | 1.7093 | 1.7118 |
| code_cpp | 0.00163 | 99.2% | 1.3899 | 1.3880 |
| prose_en | 0.00191 | 99.2% | 4.7900 | 4.7727 |
| prose_de | 0.00304 | 96.5% | 6.1302 | 6.1563 |
| prose_zh | 0.00221 | 98.4% | 3.1425 | 3.1448 |
| long16k | 0.00034 | 99.6% | 1.0566 | 1.0575 |
| long48k | 0.00033 | 100% | 1.0828 | 1.0833 |

Against the FP32 reference, custom is slightly closer than stock:

| Text | KL ref vs stock | KL ref vs custom | top-1 stock / custom |
| --- | --- | --- | --- |
| code_py | 0.00116 | 0.00102 | 98.6% / 98.6% |
| prose_de | 0.00309 | 0.00289 | 97.1% / 97.3% |

Custom W4 (the MTP verify path) is bit-identical to custom W1 on every text. For scale: the KL between the official
Maya-L (MXFP4) and Maya-M (IQ3_S) quantizations is 0.0197, about 12 times the custom-vs-stock difference.

All rows: [results.jsonl](results.jsonl) and [results_ref.jsonl](results_ref.jsonl); print them with
`python3 table.py results.jsonl results_ref.jsonl`.

## Rerunning

1. Build stock v1.2.28 with the driver patch (same CMake options as this branch, see [../README.md](../README.md)):

   ```sh
   mkdir stock && git -C <maya checkout> archive 63f431a | tar -x -C stock
   (cd stock && patch -p1 < <this folder>/stock-v1.2.28-tf-driver.patch)
   ```

2. Build the token id files (checked against [ids.sha256](ids.sha256)):

   ```sh
   python3 make_ids.py --maya <maya v1.2.28> --llama <llama.cpp at 017c3a785> \
       --polystrata <PolyStrata 0.1.45-poly.9> --tokenizer <model tokenizer folder> --out work
   ```

3. Run with the model paths set (the server must not hold the GPU):

   ```sh
   export MODEL=<MXFP4_MOE GGUF, first shard> MTP=<MTP GGUF> STOCK_BIN=<stock>/build-hip/maya-nemochonk
   WORK=work ./batch.sh       # custom and stock vs stock W1, about 35 minutes
   WORK=work ./batch_ref.sh   # both vs the FP32 reference, about 25 minutes
   python3 table.py work/results.jsonl work/results_ref.jsonl
   ```

Every logits row is 1 MiB (262144 floats); the scripts delete test rows after comparing. Before reading a "quality
changed" result, check that a build is deterministic run to run (two `run_custom.sh` runs, `cmp.py`, identical rows).
