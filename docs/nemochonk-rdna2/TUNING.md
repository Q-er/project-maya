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
| FP16 attention, CPU-computed experts beside the GPU | not done: FP16 changes the output; CPU and DMA share the same RAM bandwidth |

## Open levers

1. **Decode: hide the miss copies.** A DMA-based copy of predicted misses one layer ahead (about two thirds of misses
   are predictable) would overlap copies with compute; estimated +25-30% decode. It needs a stager that cannot stall
   the compute stream.
2. **Long-context prompts: `k_idx_score_tiled`** (about 1 s per 10K step at 90K context, ~35% of FP32 peak).
   Stock's multi-CTA indexer top-k and vectorized Q8 scorer (stock commit `9bc6a1b7`) are worth a look.
3. **Dense Q8_0 prompt GEMMs** (about a third of prompt time); no matrix units on RDNA2, so only better tiling helps.
4. **Repeated long prompts.** Conversations are kept in host RAM (`NC_KEEP_CAP`, `NC_KEEP_MIB`), but a prompt that
   matches no kept conversation is read again from the start. Stock's session parking (`MAYA_NC_SLOT_KEEP`,
   `id_slot`, v1.2.31-v1.2.32) is the model for a fix.

## Porting to stock's engine

Stock's engine computes RAM experts on the CPU and differs in its data structures, so nothing here applies as a
patch. Roughly in order of how self-contained it is:

- **Kernels that take plain buffers:** `k_attn_flash_rdna2_list` / `_sparse`, `k_idx_score_dec`, the MXFP4 int8
  decode bodies (`k_up_mxfp4_i8`, `k_down_mxfp4_i8`), the Q8_0 GEMV / GEMM shapes. They need stock's tensor layouts
  and the same teacher-forced check (`validation/`).
- **Attention over the top-k lists** at decode and prompt time: depends on how stock stores the indexer's choices.
- **Engine structure:** the VRAM expert cache fed over PCIe, the prompt arena, `NC_CHUNK`-sized steps, `NC_FILL`.
  Stock has its own placement (VRAM / RAM on CPU / SSD tiers); this is the largest piece and the one decode depends on.
