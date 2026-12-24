# RX 6800 XT (gfx1030): NemoChonk prompt, hot-cache and decode switches

These environment switches speed up NemoChonk (Mistral 5 Nano 95B-A7B MXFP4) on a
16 GB AMD GPU without WMMA, where most experts live in system RAM. Each switch is
off by default and is turned on with `=1` (`MAYA_NC_MTP_VOCAB` takes a row count). With all of them off the engine behaves
as stock. They were written for and measured on one machine only: RX 6800 XT
(gfx1030, 16 GB, PCIe 4.0 x16), i5-12400F, 62 GB RAM, 131072 context with KV
streaming, `--reserve-gb 0.25`. On other GPUs they are untested.

## The full set

```sh
export MAYA_NC_DP4A_STAGE=1 MAYA_NC_PIN_RAM=1 MAYA_NC_PIN_DIRECT=1 MAYA_NC_BATCH_MAX=4096 \
       MAYA_NC_Q8_TILED=1 MAYA_NC_MOE_TILED=1 MAYA_NC_MOE_T8=1 MAYA_NC_MOE_Q8_EPI=1 \
       MAYA_NC_F32_TILED=1 MAYA_NC_F32_T128=1 \
       MAYA_NC_IDX_TILED=1 MAYA_NC_IDX_T128=1 MAYA_NC_IDX_DYN=1 MAYA_NC_ATTN_DPP=1 \
       MAYA_NC_KV_PROMPT_COPY=1 MAYA_NC_WS_POOLED=1 MAYA_NC_SLIM_WS=1 MAYA_NC_VISION_SCRATCH=1 \
       MAYA_NC_EXP_PROMOTE=1 MAYA_NC_PROMOTE_DMA=1 MAYA_NC_PROMOTE_ASYNC=1 \
       MAYA_NC_PCIE_KEEPALIVE=1 MAYA_NC_ROUTER_PAIR=1 MAYA_NC_SHEXP_UP_PAIR=1 \
       MAYA_NC_STEERED_GRAPH=1 MAYA_NC_MTP_VOCAB=16384 \
       MAYA_NC_MOE_T1_FAST=1 MAYA_NC_PREFILL_FMA=1 MAYA_NC_Q8_FAST_TILE=1 \
       MAYA_NC_PREFILL_FAST=1 MAYA_NC_DECODE_FMA=1 MAYA_NC_STAGE_BATCH16=1
```

On this card, pass `--kv q8 --cpu-threads 6 --spec-min-p 0.35` and set the stock
`MAYA_NC_KV_VRAM_CTX` to the context length (131072). Q8_0 KV frees 708 MiB of VRAM
(+205 expert slots) while matching FP16 KV on both quality (TF-KL 0.0030 vs FP32 ref)
and prompt speed via the dedicated Q8 DPP attention and tiled indexer kernels.
`MAYA_NC_SLIM_WS=1` reclaims another ~390 MiB of unused non-WMMA workspace (+110
expert slots, 2545 VRAM experts total at batch 4096). `MAYA_NC_PIN_DIRECT=1` DMAs
staged experts directly from the pinned RAM arena instead of copying them through a
host bounce buffer (+12-21% on long prompts). With 2-MiB static hugepages pre-allocated
(`sysctl -w vm.nr_hugepages=20000`), `MAYA_NC_ARENA_HUGEPAGES=1` cuts load time by
~26% and speeds up CPU-MoE decode by 2-7%. `MAYA_NC_PIN_RAM=1` registers the ~39 GB
RAM expert arena with the GPU. With session parking, also set `MAYA_NC_PIN_STABLE=1`
(and leave `MAYA_NC_SLOT_LOCK` off) so the kernel does not evict GPU queues when RAM fills
(see "GPU queue evictions under memory pressure"). `MAYA_NC_BATCH_MAX=8192` still trades
~343 VRAM experts for slightly faster long prompts, so 4096 remains the better default.

## Results

| | stock v1.2.33 | all switches (f16 KV) | all switches (`--kv q8`, 6T, + 2026-12-24 opts) |
|---|---|---|---|
| VRAM expert slots (131K ctx, +MTP) | | 2230 | 2545 (+315 slots) |
| 16K-token prompt (serve, `EXP_PROMOTE=0`) | 56.0 s (292 tok/s) | 9.2-9.3 s (~1770 tok/s) | 8.49 s (1929 tok/s) |
| 16K-token prompt (serve, `EXP_PROMOTE=1`) | | ~9.5 s (~1714 tok/s) | 9.31-9.38 s (1747-1760 tok/s) |
| 48K-token prompt (serve) | | 29.2 s (1682 tok/s) | 27.15-28.05 s (1752-1810 tok/s) |
| 3K code prompt (serve) | | 1645 tok/s | 1711-1718 tok/s |
| decode 48K ctx (serve, greedy MTP+lookup) | | 89.1 tok/s | 93.4-95.7 tok/s |
| decode 3K C++ (serve, greedy MTP+lookup) | | 67-70 tok/s | 74.1-81.8 tok/s (w/ hugepages) |
| decode 3K Python (serve, greedy MTP+lookup) | | 62-65 tok/s | 69.0-72.5 tok/s (w/ hugepages) |
| decode 16K ctx (serve, greedy MTP+lookup) | | 65.8 tok/s | 70.8-71.2 tok/s |

Teacher-forced logits against the FP32 CPU reference (`--backend cpu --kv f32`,
German prose, 512 scored tokens) with every switch on (`--kv q8`): KL 0.0030, top-1
97.3%, ppl 6.14 against 6.15 for the reference. Stock scores 0.0027 / 98.4% / 6.19.
Run-to-run differences in the CPU/GPU expert split alone are ~0.002 KL.

## Switches

| Switch | What it does | Needs | Output |
|---|---|---|---|
| `MAYA_NC_DP4A_STAGE` | Stages a prompt's RAM experts to the GPU without WMMA through the grouped dp4a kernels (stock runs all of them on the CPU lane on HIP without WMMA). 16K prompt 56.0 -> 30.6 s. | | same int8 math |
| `MAYA_NC_PIN_RAM` | Page-locked RAM expert arena, staged experts are copied from it directly (port of mw00/project-maya#1898). Stage copy 357 -> 135 us per expert. | | identical |
| `MAYA_NC_PIN_STABLE` | Locks the registered RAM expert arena in RAM (`mlock`) and keeps it out of transparent huge pages, so the kernel does not swap, collapse or move its pages while the GPU maps it (see "GPU queue evictions under memory pressure"). Needs `RLIMIT_MEMLOCK` above the arena size. No measurable cost in decode or prompt speed. | `PIN_RAM` | same math |
| `MAYA_NC_BATCH_MAX` | Up to 4096 (or 8192) tokens per prompt step on a single discrete GPU, so each RAM expert is read once per 4096 tokens. | | split differences only |
| `MAYA_NC_Q8_TILED` | Tiled Q8_0 prompt GEMM, 128 x 128 tiles, 8 x 8 int8 dp4a outputs per thread (~36 TOPS). | | same int8 products |
| `MAYA_NC_MOE_TILED` | Tiled grouped MXFP4 expert GEMM (128-row x 64-pair tiles) for VRAM and staged experts. | | same int8 products |
| `MAYA_NC_MOE_T8` | 256-row x 64-pair expert tiles, 8 x 8 per thread. | `MOE_TILED` | bit-identical |
| `MAYA_NC_MOE_Q8_EPI` | The expert up projection writes its int8 output directly; the FP32 intermediate and its quantization pass go away. | `MOE_TILED` | bit-identical |
| `MAYA_NC_F32_TILED` | Tiled FP32 router GEMM for prompts, 64 x 64 tiles. | | FP32 order, error 2e-6 |
| `MAYA_NC_F32_T128` | 128 x 128 router tiles for steps of 1024+ tokens (1.77 -> 1.11 ms at 4096 tokens). | `F32_TILED` | bit-identical |
| `MAYA_NC_IDX_TILED` | Tiled DSA indexer scores for prompts, 64 x 64 tiles (43 -> 7.7 ms per call). | | FP32 order, error 9e-6 |
| `MAYA_NC_IDX_T128` | 128 x 128 indexer tiles for steps of 128+ tokens (8.3 -> 15.3 TFLOPS). | `IDX_TILED` | bit-identical |
| `MAYA_NC_IDX_DYN` | Indexer and sparse-attention steps of up to 512 query rows instead of 64. | | bit-identical |
| `MAYA_NC_ATTN_DPP` | MQA prompt attention reduced with DPP and `v_permlanex16` instead of LDS shuffles (gfx10+ wave32), 1430 -> 740 us per call. | | FP32 order, error 1e-7 |
| `MAYA_NC_KV_PROMPT_COPY` | With KV streaming, a prompt step copies the KV rows below the VRAM ring once per layer call instead of reading them row by row over PCIe. 96K prompt 78.3 -> 62.1 s. | KV streaming | bit-identical |
| `MAYA_NC_WS_POOLED` | The VRAM planner reserves the phase-pooled workspace it really allocates for big batches: +153 VRAM experts at batch 4096, +439 at 8192. | `BATCH_MAX` above the base | placement only |
| `MAYA_NC_VISION_SCRATCH` | The on-demand GPU vision tower borrows the idle prompt arena instead of needing ~0.85 GB of free VRAM (without it, big pictures fall back to the CPU, ~35 min for 1540 x 1540). Use it with `WS_POOLED` and `--mmproj`. | serve | bit-identical rows |
| `MAYA_NC_EXP_PROMOTE` | Stock's hot cache: moves the most used RAM experts into VRAM (decode after a 16K prompt 37 -> 48 tok/s). | | |
| `MAYA_NC_PROMOTE_DMA` | Hot-cache swaps by DMA alone, without host copies (16K prompt 11.4 -> 10.0 s). | `PIN_RAM` | same swaps |
| `MAYA_NC_PROMOTE_ASYNC` | Prompt-time swaps run on their own stream while the next chunk computes. Each layer waits for its swaps before it next uses its experts, and decode steps wait for all of them. 16K prompt 9.88 -> 9.27 s. | `PROMOTE_DMA` | bit-identical |
| `MAYA_NC_ROUTER_PAIR` | A one-token MoE step runs its FP32 router GEMV and Q8_0 latent-down GEMV (same input) in one launch: 44.6 -> 32.1 us per MoE layer, decode -1.5% per token. | | bit-identical |
| `MAYA_NC_SHEXP_UP_PAIR` | A one-token MoE step runs the shared expert's Q8_0 up GEMV and the VRAM experts' MXFP4 up projections (independent) in one launch: 144.0 -> 137.1 us per MoE layer, decode -0.5% per token. | | bit-identical |
| `MAYA_NC_STEERED_GRAPH` | A steered decode or verify step (`set_steer`: a direction projected out of every layer) runs through the CPU-MoE layer graphs instead of ungraphed. The two projections per layer sit where `run_layer` has them. Graph keys carry the flag, and `set_steer` / `clear_steer` drop the graphs. Steered steps: 1 row 23.3 -> 22.4 ms, 2 rows 32.5 -> 30.6 ms; agent-like bench (below) 49.97 -> 51.27 tok/s. | steering on | greedy logprobs within run-to-run noise |
| `MAYA_NC_MTP_VOCAB=N` | The MTP draft head scores token ids below N plus the ids the inputs have held, instead of all 262144 rows of the shared Q8_0 LM head. Those ids are gathered into a VRAM cache of `MAYA_NC_MTP_VOCAB_CACHE` rows (default 16384, ~51 MiB), oldest first out, and filled at the next draft. A fused GEMV + online softmax computes the head; a tree reduction replaces the one-thread final pass (66 us). Draft head 1.67 ms -> ~0.15 ms per MTP step. Four 300-token runs each: drafting time 1878 -> 865 ms (code and Chinese prose), decode sum -5.3%; German/English prose, 48K context and code -3.5 to -6.8%, sum -4.9%. MTP drafts kept 83-85% with N = 8192, 16384 or 32768 (84-87% without). A sampled draft (temperature above 0) gets the subset's logits and -1e30 elsewhere, so it draws from the subset; the verify accepts with min(1, p / q) for that q, so the output distribution stays exact. Temperature 1.0, min_p 0.005, 16 seeds x 2 prompts x 64 tokens: drafting time 5712 -> 2802 ms, decode -7.3%, MTP drafts kept 64.0 vs 65.7%, mean logprob of the sampled tokens equal within the standard error. A value at or above the vocabulary size keeps the whole head (fused kernel only). | MTP drafting, Q8_0 head in VRAM, one GPU | drafts only; the verify reads the full head, outputs within run-to-run noise |
| `MAYA_NC_PCIE_KEEPALIVE` | Each decode or verify step starts one wave on a side stream that reads a host-mapped word every ~4 us, which removes the extra launch wait described below. The step parks the wave when it returns, because `hipFree`, `hipHostFree` and device syncs wait for every stream. Decode 3-5% faster: 800 tokens 15.55 -> 15.0 s, 400 tokens after 16K 8.16 -> 7.81 s, serve with MTP 47.6 -> 49.6 tok/s. | single GPU | identical (the wave writes nothing) |
| `MAYA_NC_MOE_T1_FAST` | Dedicated `M == 1` (`__launch_bounds__(256)`) MXFP4 decode kernels (`shexp_up_moe_up_pair_t1`, `moe_up_mxfp4_t1`, `moe_down_slot_mxfp4_t1`), cutting VGPRs from 119-120 down to 34-67 (0 spills). Plain decode +1.4%. | | bit-identical |
| `MAYA_NC_PREFILL_FMA` | Explicit `__fmaf_rn` (working around global `-ffp-contract=off`) in Q8 tiled GEMM, MoE tiled8, and GDP WY mat/state kernels, plus tiled8 dispatch for staged MoE DOWN. 16K prompt +3.4%, 48K +4.8%. | `Q8_TILED`, `MOE_T8` | KL 0.0031 vs FP32 ref |
| `MAYA_NC_Q8_FAST_TILE` | Block-major coalesced Q8 activation quantizer (`quant_x_q8_bm_kernel`, 13 VGPRs) and zero-bank-conflict LDS indexing (`tr*4`/`64+tr*4`, `tc*4`/`64+tc*4`, `lhalf<<4`, `lk<<3`) in `gemm_q8_0_packed_tiled_kernel` (36.15 -> 41.94 TOPS standalone, 189 VGPRs) and `moe_mxfp4_grouped_tiled8_kernel`. 16K prompt +4.25% (-361 ms), 48K +1.85%. | `Q8_TILED` | KL 0.0027 vs FP32 ref |
| `MAYA_NC_PREFILL_FAST` | Zero-bank-conflict FMA `128 x 64` tiles for staged MoE DOWN (107 VGPRs, doubles `grid.x` from 3 to 6 to fill 72 CUs at 2x occupancy), software-pipelined Q8 DPP attention with exact uniform `ps == 0.0f` skip (51 VGPRs), `sacc=0` init skip, and explicit FMA in `gdp_conv_batch_pf_kernel`. 16K prompt +4.93% (-447 ms), 48K +2.20%. | `MOE_TILED`, `ATTN_DPP` | KL 0.0034 vs FP32 ref |
| `MAYA_NC_SLIM_WS` | On non-WMMA HIP MXFP4 models with `MOE_TILED=1` and `MOE_Q8_EPI=1`, prefill never writes to `w.exp_up` and never touches `w.x16`. Shrinks `w.exp_up` to `min(bm, 32)*k*Fx` and drops `w.x16` in both planner and allocator, freeing ~390 MiB at batch 4096 (+110 VRAM experts: 2435 -> 2545) and ~805 MiB at batch 8192 (+223 experts: 1979 -> 2202). Also updates the load-time staging probe to measure the active `OUT_Q8` fast-tile kernels. | `MOE_TILED`, `MOE_Q8_EPI` | placement only |
| `MAYA_NC_DECODE_FMA` | Explicit `__fmaf_rn` in the decode `gdp_step_reg_batch_kernel`. | | KL 0.0030 vs FP32 ref |
| `MAYA_NC_STAGE_BATCH16` | Stages 16 experts per batch across 4 ring banks instead of 8 x 8 (same 64-expert ring VRAM), doubling staged MoE DOWN workgroups to saturate 72 CUs and halving staging launches. Best combined with `MAYA_NC_PIN_DIRECT=1`. | `DP4A_STAGE` | identical |
| `MAYA_NC_ARENA_HUGEPAGES` | Allocates the RAM expert arena with 2-MiB static hugetlb pages (`mmap(MAP_HUGETLB)` with transparent fallback, skips `mlock`, counts `HugePages_Free` in available RAM). Needs pre-allocated hugepages (`vm.nr_hugepages=20000`). Cuts load time ~26% (32.2 -> 23.8 s) and CPU-MoE expert latency 2.3-3.7% (+4-7% decode). | Linux hugetlb | identical |

`--kv q8` on gfx1030 now also uses dedicated DPP attention (`attn_causal_mqa_256_q8_dpp_kernel`,
18 KiB LDS, `v_dot4_i32_i8`, 42-51 VGPRs) and tiled Q8 indexer kernels (`indexer_scores_tiled64/128_f16_kernel<true>`),
bringing 48K prompt throughput from 629.5 tok/s up to 1738-1810 tok/s while freeing 708 MiB VRAM (+205 expert slots).

`--mtp` also loads the `nemochonk-mtp` drafter files made for the merbanan engine.
In serve, decode goes 43.8 -> 46.4 tok/s with 75-80% of drafts kept. On this machine
MTP is close to break-even against plain decode, because a verify step of 2-4 tokens
touches more RAM experts and the drafter's own weights take ~135 VRAM expert slots.
`PCIE_KEEPALIVE` speeds up serve with `--drafting auto` from 47.6 to 49.6 tok/s
(two runs each), `--drafting off` from 48.0 to 50.1 tok/s.

"Bit-identical" means that teacher-forced logits over a 16K- or 48K-token prompt
match bit for bit with and without the switch. All RAM experts are staged in that
check, so the CPU/GPU split cannot change between runs.

## Where the time goes

16K-token prompt, batch 4096, all switches (rocprofv3, profiler outliers removed):
about 8.3 s of GPU kernels in 9.2 s.

| Part | GPU time |
|---|---|
| dense Q8_0 GEMMs | 3.4 s |
| MXFP4 experts (VRAM + staged) | 2.0 s |
| GDP | 1.0 s |
| sparse MQA attention | 0.85 s |
| router, indexer, norms, quantization | ~1 s |

The CPU expert lane (about 12 us per expert-token pair) runs alongside, and the
stage solver balances it against the GPU. The stage DMA (~114 experts per layer and
4096 tokens) runs while the GPU still works on the mixer, so it keeps PCIe only about
20% busy. The GPU is the limit, so faster GPU kernels move more experts off the CPU.
Every kernel above runs at a plateau: dense Q8_0 at ~35 TOPS for every shape,
MXFP4 experts at ~30 TOPS. With dp4a and per-block scales, roughly 60 TOPS is the ceiling.

Decode takes ~20 ms per token: ~15.5 ms of GPU kernels, about 750 launches in one
graph per token, the LM head alone 1.7 ms. Only ~0.2 ms goes to waiting for the
CPU experts, and the hot-cache swaps take 0.1-0.3 ms. Decode is bound by GPU
memory bandwidth and by the launch count, not by the CPU lane.

The launch gaps alone cost ~2.5 ms per token:

- A dependent kernel starts ~2.2 us after the previous one ends inside a graph.
- That becomes ~6.3 us when the previous kernel ran longer than ~15-25 us, whatever
  it did (memory-bound or a pure spin), in a graph and in a plain stream alike. It
  looks like command-processor behaviour: `HSA_ENABLE_INTERRUPT`, `HSA_ENABLE_SDMA`,
  `GPU_MAX_HW_QUEUES` and `HIP_FORCE_DEV_KERNARG` change nothing.
- About 224 of the ~750 gaps per token are of the long kind.

The extra ~4 us goes away while some wave on the GPU keeps reading host memory every
few microseconds (`MAYA_NC_PCIE_KEEPALIVE=1`). A wave that only sleeps or polls VRAM
does not help. Most likely the host link or the command processor's host path drops
into a low-power state when it has had no traffic for ~10-20 us; the ASPM policy here
is the firmware default.

A kernel launched without the AQL barrier bit (`hipExtAnyOrderLaunch`) that waits
in its first instructions for a counter written by its producer starts 0.4 us after
the producer ends. Stream capture drops that flag, though, so within a graph the
gap stays. Using it for decode would mean eager (non-graph) launches plus a
wait/signal prologue and epilogue in every decode kernel.

## Decode roofline

One decode token reads ~5.5 GB of weights: 3.74 GB of non-expert layers, the 0.86 GB
Q8_0 LM head and ~0.94 GB for ten of 512 MXFP4 experts in each MoE layer. At the
RX 6800 XT's 512 GB/s that caps plain decode at ~90 tok/s, even with every weight in
VRAM and every kernel at full bandwidth.

A kernel trace of one token with all switches shows ~15.5 ms of GPU work and ~2.6 ms of
launch gaps (641 kernels, ~4 us each), i.e. ~18.2 ms per token or ~55 tok/s. The LM head
alone takes 1.7 ms at ~500 GB/s. The other GEMVs average ~70% of peak. Each further
horizontal fusion saves one gap (~4 us) per layer.

More than 80 tok/s would need ~12.5 ms per token: almost every kernel at peak bandwidth
and nearly no gaps. A realistic way past that is drafting several tokens per weight read
(MTP or lookup) with a higher acceptance rate, not faster single-token kernels.

How far drafting is from that today: three 400-token server requests with MTP and lookup
(`--drafting auto`) offered 113 drafts and kept 55 (MTP 31 of 53, lookup 24 of 60), so
only ~5% of the 1200 tokens came from drafts. The server also hit 56-65% of the experts
in VRAM against ~85% in the repetitive CLI prompt, which is most of the gap between
~49 tok/s served and ~55 tok/s on the CLI.

The engine's existing `MAYA_NC_MTP_MIN_K=1` (always draft at least one MTP token; the
verify keeps the output exact) beats the timing-based policy with these switches: 12
interleaved 400-token requests each, 51.7 vs 50.7 tok/s at temperature 0 and 48.8 vs
47.7 tok/s at temperature 1.0.

## Decode at long context: the CPU experts

Bench: three code prompts of 33K, 58K and 68K tokens, each answered three times with
600 tokens. The prompt is reused, so this measures decode only. Server defaults apply:
temperature 1.0, MTP and lookup drafts. Two diagnostics show where a step's time goes.
`MAYA_NC_POLICY_LOG=1` appends the draft policy's measured verify cost per row count to
each request's log line. `MAYA_NC_MOE_TIMING=1` prints the host's time per CPU-MoE layer
call: the wait for the GPU's routing, then the CPU expert batch.

| rows in the step | verify ms | host wait per MoE layer | CPU batch per MoE layer | CPU experts per layer |
|---:|---:|---:|---:|---:|
| 1 | 21.9 | 267 us | 417 us | 4.6 |
| 2 | 31.4 | 343 us | 670 us | 7.5 |
| 4 | 48.5 | 463 us | 1174 us | 13.2 |
| 8 | 83.9 | 644 us | 2013 us | 22.5 |

What the numbers show:

- **Two halves of each MoE layer.** The 28 MoE layers cost almost exactly the sum of
  the two columns: 28 x (267 + 417) us = 19.2 ms of a 21.9 ms one-row step.
- **The wait is GPU time on the critical path.** It covers the previous layer's
  combine, any dense or attention-only blocks in between, the next layer's norms, its
  router and its pack. The mixer, the shared expert and the VRAM experts of a layer
  already overlap the CPU batch, because the routed input is read before the mixer.
- **The CPU batch is at the RAM limit.** It costs ~90 us per expert. A standalone
  test streams 3.2 MB experts split over 10 threads at ~39 GB/s, ~85 us each, the same
  with or without transparent huge pages. Only fewer RAM experts (more VRAM hits) make
  this part cheaper.
- **Each extra row costs ~8-9 ms,** about 3 more RAM experts per layer. That is why
  drafts pay off less at long context than in short prose. On these prompts 60-73% of
  the drafts are kept.
- **The GPU part.** With the CPU batch replaced by zeros (outputs wrong, timing only),
  a one-row step takes 18.1 ms. That is the GPU's own part, wait included.

### The KV cache: streamed or all in VRAM

At a 131072-token context, stock streams the KV cache (`kv: auto/stream 32768`): the
newest 32768 positions stay in VRAM, the rest lives in pinned RAM, and the sparse
attention reads the selected older keys over PCIe. That saves 0.84 GiB of VRAM for
~270 expert slots. On a 98K-token context, a decode trace shows what it costs: the
sparse attention takes 2.67 ms per token instead of 0.65 ms at 3K. The stock switch
`MAYA_NC_KV_VRAM_CTX=131072` (or `--kv-streaming off`) keeps the whole cache in VRAM:

| `MAYA_NC_KV_VRAM_CTX` | VRAM experts | decode 3K | decode 98K | decode 98K, drafts | prompt 98K |
|---|---:|---:|---:|---:|---:|
| 32768 (stock's auto pick) | 2496 | 50.3 tok/s | 48.1 tok/s | 66.0 tok/s | 1549 tok/s |
| 65536 | 2408 | 50.7 tok/s | 50.7 tok/s | | 1575 tok/s |
| 131072 (no streaming) | 2234 | 50.6 tok/s | 52.3 tok/s | 71.3 tok/s | 1554 tok/s |

The 262 experts that leave VRAM are the coldest ones, so short contexts lose nothing
measurable, and long ones gain 8-9%. Plain decode gives the same tokens in all three
settings (200 tokens at 3K and at 98K). Session parking takes the same time either way.

## Session parking with several clients

With one server and several agents, each switch to another conversation used to read
its whole prompt again. Stock's `MAYA_NC_SLOT_KEEP=1` parks the conversations that are
not live (KV cache, GDP state and restore points) in RAM and takes them back when their
next turn comes. Two serve-side switches make it work for that case; neither depends on
the GPU:

| Switch | What it does | Needs |
|---|---|---|
| `MAYA_NC_SLOT_STEERED` | Steered conversations (a control vector or another steering setting on) are parked too. Stock never parks them. They are never written to the slot file, which does not record the setting; a change of the setting already gives every parked conversation up (in RAM and in the spill directory). | `SLOT_KEEP` |
| `MAYA_NC_SLOT_SHARED_COPY` | A parked conversation that a new prompt shares only a start with (e.g. the same system prompt), and would cut by `MAYA_NC_SLOT_MIN` tokens or more, is taken back as a copy and stays parked. Stock takes it back as a move, so the new conversation overwrites it and its next turn reads from 0. The copy is read straight from the parked bytes, not duplicated first. | `SLOT_KEEP` |
| `MAYA_NC_SLOT_SPILL_DIR=D`, `MAYA_NC_SLOT_SPILL_MIB=N` | A parked conversation that the RAM limits (`SLOT_CAP`, `SLOT_MIB`) give up is written to a file in D instead (at most N MiB of files together, the least recently used given up first). Its history and restore-point positions stay in RAM for matching; a prompt that it reaches further than the live and the parked ones reads it back and deletes the file. Files are written with `fdatasync` and dropped from the page cache, so they do not push the engine's memory out. They belong to one process (named by its pid; files of other pids are removed at the start, its own at the end) and are given up when the steering setting changes, as the RAM ones are. | `SLOT_KEEP`, a fast SSD |
| `MAYA_NC_SLOT_LOCK` | Parked conversations are locked in RAM (`mlock`, best effort). The locked bytes count against `MAYA_NC_SLOT_MIB`. It was added after one take-back of a 49K-token conversation took 131 s instead of ~0.1 s, which was taken for a wait on swap; it was most likely a GPU queue eviction (see below). Better left off: with `PIN_STABLE` it brought long stalls back (see below). | `SLOT_KEEP` |

Four interleaved chat conversations of 16K-51K tokens (same system prompt), three
rounds of greedy 48-token answers, every request steered, `MAYA_NC_SLOT_CAP=4`:

| | follow-up turn | 12 requests |
|---|---|---|
| `SLOT_KEEP=1` alone | 12-36 s (prompt read again) | 320 s |
| + `SLOT_STEERED=1` | 1.9-2.3 s, but one conversation was overwritten (24.7 s) | 146 s |
| + `SLOT_SHARED_COPY=1` | 1.6-2.1 s | 123 s |

Parking and taking back a conversation used to cost ~0.7-1.0 s at 35K-51K tokens. The
restore points (~50 MB of GDP state each) now move between the conversation and the
backend instead of being copied, and the state is written without a zero-filled
buffer first: a 49K-token conversation is set aside in ~200 ms (was 114-397 ms) and
taken back in ~63 ms (was 59-477 ms), a 25K one in ~113 ms and ~44 ms. The log lines
`slots: set aside ...` and `slots: took back ...` give the time. A parked
conversation holds 0.42-0.83 GiB at 16K-51K tokens (KV rows and 8 restore points), so
`MAYA_NC_SLOT_MIB` should leave room in RAM next to the pinned expert arena. The
answers match unparked runs as closely as two unparked runs match each other (the
hot-cache CPU/GPU split varies between runs).

With several agents on one server, more conversations are often in flight than fit in
RAM next to the expert arena, and every conversation the RAM limits give up is read
from 0 at its next turn. `MAYA_NC_SLOT_SPILL_DIR` moves it to the SSD instead. Three
conversations of 49K, 25K and 26K tokens, `MAYA_NC_SLOT_CAP=1` so that every switch
goes through the disk (PCIe 4.0 NVMe):

| | write to disk | read back | follow-up turn |
|---|---|---|---|
| 49K tokens (812 MiB) | 709 ms | 538 ms | 1.07 s (29.9 s read from 0) |
| 25K tokens (518 MiB) | 431 ms | 304 ms | 1.0 s (14.7 s read from 0) |

A thread of its own writes the file while the request that caused it goes on (writing
it in line made those follow-up turns 1.4 s and 1.2 s); a prompt that needs a file still
being written waits for it. The follow-up turns match the RAM-only run token for token
(logprobs within 0.01).

### GPU queue evictions under memory pressure

On HIP, `MAYA_NC_PIN_RAM` registers the RAM expert arena with the GPU (`hipHostRegister`),
but its pages are not pinned: the amdgpu driver follows the range through MMU notifiers.
When the kernel swaps out, migrates (compaction) or collapses into a huge page any page
of it, the driver evicts all of the process's GPU queues and maps the whole range again
before they run on. With tens of GB registered, that takes seconds each time. The time
shows in `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`. Parked conversations fill
the RAM next to the arena, and the kernel starts to swap.

An agent-style replay shows it: seven interleaved conversations of 3K-50K tokens, four
rounds of 32-token answers (28 requests, each follow-up adds 200-1200 tokens), 2 GiB for
parked conversations in RAM and 3 GiB in the spill directory, `SLOT_CAP=8`. The RAM is
full and the small swap is in use:

| `PIN_STABLE` | `SLOT_LOCK` | longest request | queues evicted | 21 follow-up turns |
|---|---|---|---|---|
| off | on | 14 s (one set-aside 12 s) | | 45.0 s |
| off | on | hung after 24 requests (GPU idle, two threads spinning) | | |
| off | on | 134 s (a 49K-token first prompt, 30 s otherwise) | 113 s | 32.7 s |
| off | off | 26 s (one set-aside 24 s) | 54 s | 56.6 s |
| on | on | 53 s (one set-aside 51 s) | 9 s | 95.1 s |
| on | off (two runs) | follow-ups 3.1 s and 1.9 s at most | 7 s | 34.3 s, 31.8 s |

`PIN_STABLE=1` with `SLOT_LOCK` off is the only combination without stalls. Locked
parked conversations take RAM that the kernel then makes room for elsewhere, and the
kernel's compaction still moves locked pages; `vm.compact_unevictable_allowed=0` keeps
it off them too (not measured here). `PIN_STABLE` changes no math: in greedy decode two
of three test prompts gave the same tokens and the third diverged after 45 tokens, and
the replay answers differ between runs only as much as two runs of one setting do.

## Tried and not adopted

- A sharper draft distribution for sampled requests (draws from q^(1/t), renormalized;
  exact for any t, since the verify accepts with min(1, p / q) for that q): at
  temperature 1.0, 16 seeds x 2 prompts, t = 0.8 and 0.6 kept 63.5% and 63.6% of the
  MTP drafts against 64.6% for t = 1, and decode did not get faster.
- WY matrices of the next GDP wave on a second stream: the state kernel slowed from
  ~180 to ~260 us next to it, under 1% gain.
- Swap DMA in both PCIe directions at once on two streams: within the noise.
- Fewer prompt-time swaps (8 or 16 per layer): faster prompts, but decode fell from
  49 to 43 tok/s.
- Router top-k picked by one wave instead of the block: bit-identical, only 2.4 us
  saved per call.
- Two K blocks per LDS stage, peeling, or deeper prefetch in the Q8_0 GEMM:
  slower or unchanged.
- Row prefetch in the decode GEMV; register prefetch in the GDP state kernel (it is
  LDS-bound): unchanged or slower.
- 16 instead of 8 stage banks (a 128-expert ring): bit-identical, the same prompt time
  (median 9.21 vs 9.17 s), 64 fewer VRAM experts. The DMA is already hidden.
- Decode-time hot-cache swaps in the background: they cost only 0.1-0.3 ms per token
  without a profiler (rocprofv3 inflates them to ~2 ms).
- Decode MXFP4 expert GEMVs with the weight rows first copied to LDS by aligned loads,
  or with 32-128 rows per block: bit-identical, 0-20% slower. They read ~290 GB/s; the
  17-byte blocks would need another weight layout.
- Expert tiles that let half-filled 64-pair tiles skip half their products: only
  ~15% of the tiles qualify, bit-identical but 7% slower.
- Decode router GEMV with the loads of several iterations issued first: bit-identical,
  -8% on a 20 us kernel.
- The decode expert slot sum folded into the kernel that waits for the CPU experts
  (one launch fewer per MoE layer): identical tokens, but no measurable gain.
- A draft-only LM head over the first N token ids alone: the ids are not ordered by
  frequency here (of generated tokens 8.7% lie above 64K, 1.8% above 128K). Adding the
  ids the context holds fixes that: 96-100% of generated prose tokens and 73% of code
  tokens are already in the context, ~90% of code with ids below 16K added. That is
  `MAYA_NC_MTP_VOCAB`.
- Part of the routed RAM experts of a decode step computed on the GPU, their weights
  streamed over PCIe, so that CPU and GPU split the RAM bandwidth. Two variants were
  built: GPU copy kernels on a side stream, and SDMA copies started by the host after
  the routing. Both gave identical tokens and no net gain. Reading host memory
  concurrently with the CPU expert batch, the DMA reached only ~15 GB/s (24 GB/s
  alone) and slowed the CPU batch by ~35% (39 GB/s alone). Copy kernels next to the
  mixer also slowed the main stream by ~100 us per layer. At one row the GPU path
  already takes as long as the CPU batch.
- Clocks are not the limit: during decode the GPU runs at ~2430 MHz shader, 1941 MHz
  fabric and 1000 MHz memory clock, with the memory controllers ~96% busy.
- The decode shared-expert down GEMV in one launch with the VRAM experts' down
  projection (like `MAYA_NC_SHEXP_UP_PAIR`, slots moved behind the shared expert's
  input): bit-identical, 7 us less per MoE layer in a trace, but over ten CLI runs 4
  were ~4% slower (1 of 10 without it), so the mean got worse. Both halves are
  bandwidth-bound and overlap little.
- VRAM MXFP4 SoA weight repacking (`MAYA_NC_MOE_SOA`): lossless TF-KL (ppl 6.152),
  but net 0% on decode (VRAM MoE ~83 us is already hidden behind CPU-MoE 320-460 us)
  and -1.1 to -2.1% slower on prefill (splitting scales 1.57 MB from nibbles doubles
  cache misses).
- Lower-VGPR `sacc[8][4]` / `sacc[4][4]` split-J and `K=64` tiles for Q8_0 prompt
  GEMM: extra LDS reads outweighed occupancy gains (-4.5% to -30% slower than
  `128 x 128` 8x8 with `#pragma unroll 2`).
- Mapped host `token_embd` on HIP (`MAYA_NC_HIP_MAP_EMBD`) to enable MTP pipe graphs:
  zero-copy PCIe reads inside `embed_tokens_q8_0_kernel` slowed both MTP drafting
  (1.57 -> 1.98 ms) and long-context decode (94.3 -> 87.9 tok/s).
- 2-row unrolled `rows_n_avxvnni` + 64-byte padded `up_rem`/`dn_next` in CPU-MoE:
  -2.2 to -3.2% slower on Alder Lake (already DDR4-2933 bandwidth bound at ~37-38 GB/s;
  using `--cpu-threads 6` for 1 thread per P-core instead of 10 gives +2.65% plain
  decode cleanly).
- Expanding `kVerifyWindow` from 8 to 12 or 16: cost 36-73 VRAM expert slots and hit
  unspecialized `T > 8` kernels, dropping 48K lookup-heavy decode from 95.7 to
  83.1-83.9 tok/s.
- Larger `MAYA_NC_GDP_WY_WAVE` (32 or 64 chunks): spilled MALL/L2 working set (-1 to
  -10% slower than default 8 chunks).
- OS clock overrides (CPU governor `performance` + GPU DPM `high`): within run-to-run
  noise of `powersave` / `auto` on this machine.
