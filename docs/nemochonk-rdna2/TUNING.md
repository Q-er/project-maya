# Tuning notes: NemoChonk Nano on an RX 6800 XT

What was changed on this branch, what it gained, what did not help, and where the remaining time goes. Numbers are
from the test system in [README.md](README.md) (RX 6800 XT 16 GB, PCIe 4.0, MXFP4 GGUF, context 131072).

## How the engine spends its time

- **Prompt reading** streams every expert once per prompt step (a step is up to `NC_CHUNK` tokens), so the PCIe copy
  is a fixed cost per step and larger steps amortize it. Within a step the grouped MXFP4 expert GEMMs and the dense
  Q8_0 GEMMs dominate; dense Q8 GEMMs are about a third of all prompt time. At long context the indexer's scoring
  (`k_idx_score_tiled`) grows with the context: about 1 s per 10K-token step at 90K context, at about 35% of the
  card's FP32 peak.
- **Decode** runs a step as a replayed HIP graph. Per token about 18-22% of the routed experts miss the VRAM cache;
  they are copied over PCIe before the expert GEMVs that need them, one after the other. 400 tokens took 9.3 s: about
  4.6 s compute and 3.8 s copies. Without misses (`NC_FAKEHIT=1`, a measurement switch with wrong output) the card
  decodes at about 87 tok/s, so 80+ tok/s needs the copies hidden behind compute, not faster kernels.

## Features and switches

Switches are environment variables read once at start. "Default" is the code's default; the start script
([run-server.sh](run-server.sh)) sets `NC_CHUNK=10240`, `NC_GRAPHS=1`, `NC_MTP_VOCAB=131072`, `NC_HSTAGE=0`.
Features from the "engine work before the tuning rounds" commit are listed in its commit message.

### Prompt reading

| Feature | Switch (default) | Main code | Gain |
| --- | --- | --- | --- |
| Prompt steps as large as the step buffers; restore points no longer split a step | `NC_CHUNK` (4096; script 10240) | `nc_main.cpp` (`prefill_chunk`), step buffers in `nc_gpu.cpp` | 10K prompt 1390 -> 1940 tok/s |
| The step's own Q8 copy of its input, quantized once instead of once per matrix | `NC_XQ8` (on) | `b_.xq8` in `nc_gpu.cpp` | part of the round-1 gain; fixed an overwritten input when the buffer fit exactly |
| The prompt arena claimed only as far as the step needs, so short prompts keep cached experts | `NC_ARENA_FULL=1` restores the old behavior | `arena_claim()` | about +10% at 2.5K |
| Sparse prompt attention from the indexer's top-k lists instead of a mask over the whole context | `NC_PF_LIST` (on) | `k_attn_flash_rdna2_list` | 100K prompt 60.3 -> 56.4 s; one 10K step at 90K 6.8 -> 6.0 s |
| RDNA2 flash attention variant driven by the keep mask | `NC_FLASH_SPARSE` (on) | `k_attn_flash_rdna2_sparse` | - |
| Alternative Q8_0 prompt GEMM | `NC_GEMM_K2` (off) | `k_gemm_q8_0_128x64_k2` | opt-in, off by default |

`NC_PF_LIST` is bit-exact to the mask kernel when both group the tokens into the same blocks of 4. The mask path's
grouping itself depended on the context length, so a small difference against the old path is expected, not a bug.

### Decode

| Feature | Switch (default) | Main code | Gain |
| --- | --- | --- | --- |
| Indexer scores and attention over the kept keys' lists (top 2048), not the whole context | `NC_ATT_COMPACT`, `NC_TOPK_LIST` (on) | `topk_mask()` list mode, compact attention in `nc_gpu.cpp` | 11K context 52 -> 59 tok/s (CLI); without misses 67 -> 81.5 at 11K, 70 -> 86.5 at 16K |
| Decode indexer score, one thread per key with 16-byte loads (bit-identical) | `NC_IDX_DEC` (on) | `k_idx_score_dec` | part of the line above |
| Split QK and PV launches for 16 heads | `NC_QK_SPLIT` (on), `NC_PV_SPL` (32 keys a split) | `attn_qk()`, `attn_pv()` | part of the line above |
| After a prompt, refill up to N free arena slots per decode step (was 32) | `NC_FILL` (512) | `manage()` | small, at the noise level; decode after an 11K prompt 37-40 -> 44-45 together with the list attention |
| Lock RAM expert pages before registering them with the GPU, so KFD userptr eviction cannot stall every queue | `NC_MLOCK` (on) | `nc_gpu.cpp` (host arena) | stability under memory pressure |
| Decode step as a replayed HIP graph | `NC_GRAPHS` (on) | base engine | about 10% |
| MTP draft head over the first 131072 tokens; lossless by exact rejection sampling | `NC_MTP_VOCAB` (0 = all; script 131072) | `mtp_draft_step()` | halves the draft head's GEMV and copy-back |

### Bug fixes

- **Lost expert-table updates** (own commit, `upd_final()`): one `manage()` batch could name an expert twice (copied
  in, then evicted again); `k_table_set` writes in parallel, so the device table sometimes kept a pointer to a slot
  that was then overwritten. Decode used wrong expert weights after long prompts (up to +2% ppl), in one of two to
  five runs at 16K-64K once `NC_FILL=512` made it frequent. After the fix 14 of 14 repeated runs were bit-identical.
- **Overwritten Q8 input** when the quantized-input buffer fit exactly (fixed with `NC_XQ8`).
- **Host stager deadlock** (fixed; the stager stays off for the stall below).

### Check and debug tools

| Tool | Use |
| --- | --- |
| `NC_TF=N` (`NC_TF_W`, `NC_TF_REF`) | teacher-forced run: the last N ids go through decode (or verify windows of `NC_TF_W`), every row's raw logits to a file; the base of [validation/](validation/README.md) |
| `--ids @file` | the CLI reads token ids from a file, for prompts longer than an argument may be |
| `NC_SLOT_CHECK=N` | checks expert slots, the host table and the device table every N steps (found the table race) |
| `NC_ROUTE_LOG=file` | writes every decode step's expert routing |
| `NC_ARENA_DEBUG`, `NC_HS_DEBUG`, `NC_HS_STATS`, `NC_XPF_STATS` | arena, stager and prefetch diagnostics |

Before trusting a "quality changed" result, check run-to-run determinism with `NC_TF` (the first differing row).

## Tried or considered, and rejected

| What | Result |
| --- | --- |
| Host DMA stager for decode misses (`NC_HSTAGE=1`, `NC_HS_*`) | about +3 tok/s, but after a long conversation is set aside it can stall the compute stream for minutes in serve; a deadlock was fixed and a timeout with a safe fallback added, rare stalls of about 30 s remained. Off by default. |
| Cross-layer expert prefetch with shader copies (`NC_XPF=1`) | predicts about 66-69% of the next layer's misses from the current hidden state, but the shader copies slow the products they overlap: decode 49 -> 41 tok/s |
| Restricting the miss-copy kernel to a few compute units | no change; its block count was already the best |
| `NC_STAGE_CH` sweep | 6 is already the best |
| `--spec-lookup` (prompt lookup drafts) | only drafts when MTP has none; 0-3 times per 600 tokens even on copy-heavy edits |
| FP16 attention | not done: it changes the output |

An earlier note here also rejected computing experts on the CPU beside the GPU, reasoning that CPU math and DMA
copies share the same RAM bandwidth. The stock v1.2.33 measurement below shows that this was too pessimistic: stock
computes its RAM experts on the CPU and decodes as fast as this branch streams them over PCIe.

## Comparison with stock Maya v1.2.33 (2026-12-20)

Same API benchmark against each engine's server, same card, GGUF and context (131072), both with `--reserve-gb 0.25`
(stock's setup default for a discrete AMD card is 2.0), greedy, one run each (decode noise about +-2-3 tok/s).
Stock ran its defaults otherwise: `--kv auto`, `--drafting auto`, 2858 experts in VRAM and 11478 in RAM computed on
the CPU (10 threads, AVX-VNNI).

| tok/s | stock v1.2.33 | this branch (MTP, as served) | this branch without MTP |
| --- | --- | --- | --- |
| Prompt, 2.1K tokens | 266 | 1269 | 1295 |
| Prompt, 9K tokens | 334 | 2077 | 2087 |
| Prompt, 28K tokens | 346 (81 s) | 2005 (14 s) | 1972 |
| Decode, three short prompts | 41-48 (mean 44.8) | 43-47 (mean 45.5) | 43-45 (mean 43.6) |
| Decode after the 28K prompt | 49.3 | 47.2 | 40.6 |

- **Prompt reading:** this branch is 5-6 times faster.
- **Decode:** on par, and stock got there without MTP. Stock cannot read the MTP GGUF made by merbanan's
  `tools/nemochonk_mtp_gguf.py` (architecture `nemochonk-mtp`), and the main GGUF has no built-in MTP layer, so stock
  drafted only by prompt lookup, which rarely triggered. Only 28-47% of stock's expert lookups hit VRAM; the CPU
  computes the rest from RAM in about the time this branch needs to copy its misses over PCIe.
- **MTP** adds only 4-16% decode on this branch.

The benchmark, configs and raw results are not in the repository; the script sends a code prompt cut from
`llama.cpp`'s `src/llama-model.cpp` and three short generation prompts to `/v1/chat/completions`.

## Open levers

1. **Decode: hide the miss copies.** A DMA-based copy of predicted misses one layer ahead (about two thirds of misses
   are predictable) would overlap copies with compute; estimated +25-30% decode. It needs a stager that cannot stall
   the compute stream.
2. **Decode: compute part of the misses on the CPU.** Stock shows that CPU-computed RAM experts keep up with PCIe
   copies on this machine. Splitting a step's misses between CPU compute and PCIe copies, both running beside the GPU's
   work, could beat either path alone.
3. **Long-context prompts: `k_idx_score_tiled`** (about 1 s per 10K step at 90K context, ~35% of FP32 peak).
   Stock's multi-CTA indexer top-k and vectorized Q8 scorer (stock commit `9bc6a1b7`) are worth a look.
4. **Dense Q8_0 prompt GEMMs** (about a third of prompt time); no matrix units on RDNA2, so only better tiling helps.
5. **Repeated long prompts.** Conversations are kept in host RAM (`NC_KEEP_CAP`, `NC_KEEP_MIB`), but a prompt that
   matches no kept conversation is read again from the start. Stock's session parking (`MAYA_NC_SLOT_KEEP`,
   `id_slot`, v1.2.31-v1.2.32) is the model for a fix.

## Porting to stock's engine

Stock's engine computes RAM experts on the CPU and differs in its data structures, so nothing here applies as a
patch. The comparison above sets the order:

1. **Prompt reading** (5-6x): large prompt steps that stream every expert once to the GPU (`NC_CHUNK`, the prompt
   arena), the grouped MXFP4 prompt GEMMs (`k_gemm_mxfp4_*`), the Q8_0 GEMM shapes and the prompt attention over the
   top-k lists (`k_attn_flash_rdna2_list` / `_sparse`). Each needs stock's tensor layouts and the teacher-forced
   check (`validation/`).
2. **MTP for stock:** use a GGUF with a built-in MTP layer (stock's Maya-L download) or teach stock's loader the
   `nemochonk-mtp` file; with it stock's decode may pass this branch's.
3. **Not worth porting:** this branch's decode structure (the VRAM expert cache fed over PCIe, `NC_FILL`); stock's
   CPU experts match it. Decode kernels (`k_idx_score_dec`, the MXFP4 int8 bodies, attention over the top-k lists)
   only if a profile of stock's decode shows the GPU side as the bottleneck.
