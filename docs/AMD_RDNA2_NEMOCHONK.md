# RX 6800 XT (gfx1030): NemoChonk prompt and hot-cache switches

These environment switches speed up NemoChonk (Mistral 5 Nano 95B-A7B MXFP4) on a
16 GB AMD GPU without WMMA, where most experts live in system RAM. Each switch is
off by default and is turned on with `=1`. With all of them off the engine behaves
as stock. They were written for and measured on one machine only: RX 6800 XT
(gfx1030, 16 GB, PCIe 4.0 x16), i5-12400F, 62 GB RAM, 131072 context with KV
streaming, `--reserve-gb 0.25`. On other GPUs they are untested.

## The full set

```sh
export MAYA_NC_DP4A_STAGE=1 MAYA_NC_PIN_RAM=1 MAYA_NC_BATCH_MAX=4096 \
       MAYA_NC_Q8_TILED=1 MAYA_NC_MOE_TILED=1 MAYA_NC_MOE_T8=1 MAYA_NC_MOE_Q8_EPI=1 \
       MAYA_NC_F32_TILED=1 MAYA_NC_F32_T128=1 \
       MAYA_NC_IDX_TILED=1 MAYA_NC_IDX_T128=1 MAYA_NC_IDX_DYN=1 MAYA_NC_ATTN_DPP=1 \
       MAYA_NC_KV_PROMPT_COPY=1 MAYA_NC_WS_POOLED=1 MAYA_NC_VISION_SCRATCH=1 \
       MAYA_NC_EXP_PROMOTE=1 MAYA_NC_PROMOTE_DMA=1 MAYA_NC_PROMOTE_ASYNC=1
```

`MAYA_NC_PIN_RAM=1` page-locks the ~36 GB RAM expert arena, which adds up to
100 s to the load. `MAYA_NC_BATCH_MAX=8192` gives prompts about 5% more speed, but
it costs ~470 VRAM experts and 3-10% decode speed, so 4096 is the better default.

## Results

| | stock v1.2.33 | all switches |
|---|---|---|
| 16K-token prompt (CLI) | 56.0 s (292 tok/s) | 9.2-9.3 s (~1770 tok/s) |
| 48K-token prompt (CLI) | | 28.0 s |
| 98K-token prompt (CLI) | | 59.9 s |
| 80K-token cold prompt (serve) | | 46.9 s (1706 tok/s) |
| decode after the 16K prompt (CLI, greedy) | | ~49 tok/s |

Teacher-forced logits against the FP32 CPU reference (`--backend cpu --kv f32`,
German prose, 512 scored tokens) with every switch on: KL 0.0026, top-1 97.9%,
ppl 6.19 against 6.15 for the reference. Stock scores 0.0027 / 98.4% / 6.19.
Run-to-run differences in the CPU/GPU expert split alone are ~0.002 KL.

## Switches

| Switch | What it does | Needs | Output |
|---|---|---|---|
| `MAYA_NC_DP4A_STAGE` | Stages a prompt's RAM experts to the GPU without WMMA through the grouped dp4a kernels (stock runs all of them on the CPU lane on HIP without WMMA). 16K prompt 56.0 -> 30.6 s. | | same int8 math |
| `MAYA_NC_PIN_RAM` | Page-locked RAM expert arena, staged experts are copied from it directly (port of mw00/project-maya#1898). Stage copy 357 -> 135 us per expert. | | identical |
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

`--mtp` also loads the `nemochonk-mtp` drafter files made for the merbanan engine.
In serve, decode goes 43.8 -> 46.4 tok/s with 75-80% of drafts kept.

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
stage solver balances it against the GPU. The stage DMA keeps PCIe about 20% busy,
and most of the remaining GPU idle time is waiting for it. The GPU is the limit,
so faster GPU kernels move more experts off the CPU.

Decode takes ~20 ms per token: ~15.5 ms of GPU kernels (about 750 launches,
~4 us between dependent launches, the LM head alone 1.7 ms) and only
~0.2 ms waiting for the CPU experts. It is bound by GPU memory bandwidth and
launch count, not by the CPU lane.

## Tried and not adopted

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
