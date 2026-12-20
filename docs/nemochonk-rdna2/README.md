# NemoChonk Nano on RDNA2 (RX 6800 XT): the `nemochonk-rdna2` branch

This branch is a tuned build of the NemoChonk Nano engine (Mistral 5 Nano, 95B-A7B) for AMD RDNA2 cards that cannot
hold the model. The dense weights, the K/V cache and a cache of experts live in VRAM. Every expert is locked in RAM,
and a missing expert is copied over PCIe when a step needs it.

It is **not** stock Maya's NemoChonk engine. The code here is merbanan's independent NemoChonk GPU engine
([merbanan/project-maya](https://github.com/merbanan/project-maya), branch `nemochonk`, commit `1b8ae08`, on Maya
v1.2.22) plus the commits of this branch. Stock Maya (v1.2.23 and later) ships a different engine under the same name
in the same directory (`src/nemochonk/`), so the two lines cannot be merged. See
[Relation to stock Maya](#relation-to-stock-maya).

## Commits on top of `1b8ae08`

| Commit | Content |
| --- | --- |
| `serve: Mistral 5 (NemoChonk) native tool calls ...` | `serve/`: tool calls and chat template settings for Mistral 5 |
| `nemochonk gpu: RDNA2 (gfx1030) engine work before the tuning rounds` | the engine as of 2026-12-19 |
| `nemochonk gpu: RDNA2 tuning rounds ...` | prompt reading, decode, long context, check tools (2026-12-19/20) |
| `nemochonk gpu: fix lost expert-table updates (upd_final)` | a race that let decode use wrong expert weights |
| `docs: ...` | this folder |

## Test system

- AMD Radeon RX 6800 XT, 16 GB (gfx1030: RDNA2, wave32, no matrix units), PCIe 4.0 x16
- Intel Core i5-12400F (6 cores, AVX2 / AVX-VNNI), 64 GB RAM
- Linux, ROCm 7.14
- Model: `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` GGUF (53 GB, MXFP4 experts as released, no further quantization)
  and its MTP head `NemoChonk-Nano-95B-A7B-Preview-MTP-MXFP4.gguf`; context 131072 tokens

## Results

Server, OpenAI API, warm, same model, settings and context before and after the tuning rounds:

| | 2026-12-19 (before) | this branch |
| --- | --- | --- |
| Prompt, 10K tokens | 1668 tok/s | ~2050 tok/s |
| Prompt, 2.5K tokens | ~1330 tok/s | ~1480 tok/s |
| Decode, short prompt | 38-42 tok/s | 41-50 tok/s |
| Decode right after an 11K prompt | - | 44-45 tok/s |

Long prompts (CLI, one 10240-token chunk after another):

| | before the list attention (`NC_PF_LIST`) | this branch |
| --- | --- | --- |
| 100K prompt | 60.3 s | 56.4 s (1774 tok/s) |
| 64K prompt | 36.7 s | 35.2 s |
| one 10K chunk at ~90K context | 6.8 s | 6.0 s |

Stock Maya v1.2.33 on the same card (same API benchmark, it computes the experts held in RAM on the CPU) reads
prompts at 266-346 tok/s, 5-6 times slower, and decodes at 41-49 tok/s without MTP, on par with this branch. See
[TUNING.md](TUNING.md#comparison-with-stock-maya-v1233-2026-12-20).

Decode is bound by PCIe, not by the GPU: without expert misses (`NC_FAKEHIT=1`, a measurement switch, wrong output)
the card decodes at about 87 tok/s. About 18-22% of the experts a step needs are not in VRAM, and copying them costs
about as much time as the step's compute. See [TUNING.md](TUNING.md).

## Quality

Validated against stock Maya v1.2.28 and stock's FP32 CPU reference with teacher-forced logits over 3328 tokens
(code, English / German / Chinese prose, 16K and 48K context): mean KL 0.0016, top-1 agreement 98.7%, no measurable
perplexity difference (2.3252 stock vs 2.3262 this branch, NLL difference +0.0004 +- 0.0012). Against the FP32
reference this branch is slightly closer than stock. Method, scripts and results: [validation/](validation/README.md).
Rerun it after kernel changes.

## Build

The configuration this branch was built with (ROCm under `/opt/rocm`):

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_HIP=ON -DMAYA_QWEN4MOE_ONLY=ON \
      -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DGPU_TARGETS=gfx1030 -DQ4_HIP_ARCHITECTURES=gfx1030 \
      -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build-hip --target maya-nemochonk -j
```

## Run

- **Server:** copy [server-config.example.json](server-config.example.json) to `server-config.json` next to it, fill
  in the paths (`tokenizer` is a folder with the model's `tokenizer.json`, `vocab.json` and `merges.txt`), and start
  [run-server.sh](run-server.sh); it sets the engine switches the results above were measured with. `HOST` and `PORT` override the listen address (default `127.0.0.1:8080`); `PYTHON` names a Python with the
  server's requirements.
- **CLI:** `build-hip/maya-nemochonk --gpu --model <gguf> --mtp <mtp gguf> --spec 3 --ids @<file> --gen <n>` reads a
  prompt's token ids from a file (comma separated) and prints prompt and decode speed.

The settings that matter:

| Setting | Value | Why |
| --- | --- | --- |
| `NC_CHUNK` | `10240` | each prompt step streams every expert once, so larger steps read faster (10K prompt 1390 -> 1940 tok/s) |
| `NC_GRAPHS` | `1` | decode step replayed as a HIP graph, about 10% faster |
| `NC_MTP_VOCAB` | `131072` | the MTP draft head over the first 131072 tokens only; lossless (exact rejection sampling) |
| `NC_HSTAGE` | `0` | the host DMA stager gains about 3 tok/s but stalls the compute stream now and then in serve |
| `--spec 3 --spec-min-p 0.55` | | MTP drafting depth and confidence floor |
| `--max-context 131072 --reserve-gb 0.25` | | full context; the rest of VRAM goes to the expert cache |

## Relation to stock Maya

Stock Maya's NemoChonk engine (needmorevram / Peasant Smith, 170+ commits since v1.2.22) and this one share only
the directory and four file names (`nc_main.cpp`, `nc_model.cpp`, `nc_model.h`, `nc_backend.h`). A `git merge` of
stock into this branch would not bring stock's changes in; it would force a choice between the two engines.

The way back to stock is to port this branch's work into stock's engine one feature at a time, as opt-in switches,
each on its own branch from `main` (which tracks stock) and ideally as a pull request upstream. merbanan does the same
with some of his engine's ideas (page-locked RAM arena, VRAM lending, against stock v1.2.30). [TUNING.md](TUNING.md)
lists the features with their switches, kernels and measured gains as the starting point for the ports.
