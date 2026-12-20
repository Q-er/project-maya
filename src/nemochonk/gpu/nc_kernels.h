// Project Maya - nemochonk
//
// gpu/nc_kernels.h - NemoChonk's own GPU kernels (docs/nemochonk/SPEC.md): the operations maya-qwen4moe's device ops
// do not have. The matrix products are that engine's (q4_dev_ops::mm). Every launcher takes the native stream as an
// opaque pointer (q4g_ops_base::stream) and queues one kernel; all buffers are device memory, FP32.

#pragma once

#include <cstdint>
#include <string>

namespace nc {
namespace gpu {

// x[t] = RMSNorm(sum_s w[s] * S[t][s]) * norm, S: [T][hc][E]
void hc_read(void * st, const float * S, int T, int hc, int E, const float * w, const float * norm, float eps,
             float * x);
// Fused dual hyper-connection read: computes both x1 and x2 from S in a single pass.
void hc_read2(void * st, const float * S, int T, int hc, int E, const float * w1, const float * norm1, float * x1,
              const float * w2, const float * norm2, float * x2, float eps);
// S[t][i] = sum_k mix[k + hc*i] * S[t][k] + w[i] * u[t]
void hc_write(void * st, float * S, int T, int hc, int E, const float * mix, const float * w, const float * u);
// Fused hyper-connection write + next RMSNorm read (updates S in place and produces x without re-reading S).
void hc_write_read(void * st, float * S, int T, int hc, int E, const float * mix, const float * ww, const float * u,
                   const float * wr, const float * norm, float eps, float * x);
// Fused hyper-connection write + dual next RMSNorm reads (updates S in place and produces x1 and x2).
void hc_write_read2(void * st, float * S, int T, int hc, int E, const float * mix, const float * ww, const float * u,
                    const float * wr1, const float * norm1, float * x1, const float * wr2, const float * norm2,
                    float * x2, float eps);
// streams from embedding rows: S[t][s] = e[t]
void hc_fill(void * st, float * S, int T, int hc, int E, const float * e);

// the causal conv: out[t][c] = silu(sum_k ext[t + k][c] * w[c][k]) over the window [state rows (K - 1) | x rows];
// the state becomes the window's last K - 1 rows
void conv_silu(void * st, const float * x, int T, int C, int K, float * state, const float * w, float * out);

// the gated delta-product recurrence of one layer (SPEC.md 3), per head over T inputs: mixed [T][C] (q | k | v),
// beta_raw [T][h*r], alpha_raw [T][h]; S [h][d][d] (S[i][j]: i key, j padded value); out [T][h][v]
void gdp_scan(void * st, const float * mixed, int T, int C, int h, int d, int v, int r, const float * beta_raw,
              const float * alpha_raw, const float * dt_b, const float * ssm_a, float decay_min, float * S, float * out,
              float * hist = nullptr);
// Fused causal conv1d (K=4) + SiLU + exact GDP recurrence for prefill (T >= 64, hist == nullptr); skips writing mixed.
bool gdp_conv_scan(void * st, const float * qkv, int T, int C, int K, float * conv_state, const float * conv_w,
                   int h, int d, int v, int r, const float * beta_raw, const float * alpha_raw, const float * dt_b,
                   const float * ssm_a, float decay_min, float * S, float * out);
// hist (or nullptr): the state's live columns after each input but the last, [t][h][d][v] (a verify window's)
void gdp_hist_restore(void * st, const float * hist, float * S, int h, int d, int v);
void conv_rebuild(void * st, const float * old, const float * x, int keep, int C, int K, float * state);
// out = [the top index (as a float), the top logit, the softmax's sum]
void top1(void * st, const float * l, int n, float * out);
// o[t][h][:] = RMSNorm(o * silu(gate)) * norm[h*v ...] per head of v values
void gate_norm(void * st, float * o, const float * gate, int T, int h, int v, const float * norm, float eps);

// y[t] = LayerNorm(x[t]) * w + b (n values a row)
void layer_norm(void * st, const float * x, int ldx, float * y, int T, int n, const float * w, const float * b,
                float eps);

// u = relu(c * tanh(u / c))^2 in place
void relu2(void * st, float * u, int64_t n, float c);
// y += a
void add(void * st, float * y, const float * a, int64_t n);

// attention, MQA. The cache is int8 with an FP32 scale a row (K, V and the indexer key alike). Scores: sc[t][g][j] = q[t][g] . K[j] for the keys j < n0 + t + 1 (G heads of Dm values a query
// row, G * Dm <= 4096), sc rows ldsc apart
// dpos (device, may be nullptr): the position n0 read on the device (a replayed graph); n_cap > 0: the grids sized for
// that many keys (the kernels stop at the real count)
// a prompt step's attention in one pass on the matrix units (16 heads of 256); false: not for these sizes
bool attn_flash(void * st, const float * q, int T, int H, int D, const int8_t * K, const float * ks, const int8_t * V,
                const float * vs, int n0, float scale, const uint8_t * keep, int ldk, float * out);
// attn_flash's sparse step from topk_mask's lists (idx [T][ldi] in key order, cnt[t] of them) instead of its mask: the
// same products; attn_flash_list_ok: whether it runs here (the same sizes as attn_flash's, its RDNA2 kernels)
// (a debug check, NC_SLOT_CHECK) *bad grows when the n bytes at a and b differ
void dbg_cmp(void * st, const void * a, const void * b, uint64_t n, uint32_t * bad);
bool attn_flash_list_ok(int H, int D);
void attn_flash_list(void * st, const float * q, int T, const int8_t * K, const float * ks, const int8_t * V,
                     const float * vs, int n0, float scale, const int32_t * idx, const int32_t * cnt, int ldi,
                     float * out);
void attn_qk(void * st, const float * q, int T, int G, int Dm, const int8_t * K, const float * ks, int n0, float * sc,
             int ldsc, const int32_t * dpos = nullptr, int n_cap = 0);
// then, in place, softmax(sc * scale) over the causal keys kept by keep [T][ldk] (nullptr: every key)
void attn_softmax(void * st, float * sc, int T, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk,
                  const int32_t * dpos = nullptr);
// out[t][h][:] = sum_j p[t][h][j] * V[j][:] over the causal keys (H <= 16)
// (part: room for the key splits' partial sums, part_floats floats)
void attn_pv(void * st, const float * p, int T, int H, int ldsc, int n0, const int8_t * V, const float * vs, int D,
             float * out, float * part, int64_t part_floats, const int32_t * dpos = nullptr, int n_cap = 0);
// the indexer's score: sc[t][j] = scale * sum_h relu(q[t][h] . ik[j]) * w[t][h] for j < n0 + t + 1
void idx_score(void * st, const float * q, const float * w, int T, int IH, int ID, const int8_t * ik,
               const float * iks, int n0, float scale, float * sc, int ldsc, const int32_t * dpos = nullptr,
               int n_cap = 0);
// the attention cache's rows (K, V, the indexer key): q[t][:] = round(x[t][:] / s[t]), s[t] = max |x[t]| / 127
// (q, s: the cache's row 0; the call's rows go to rows n0 .. n0 + T - 1, n0 from dpos when it is set)
void quant_rows(void * st, const float * x, int T, int n, int8_t * q, float * s, int n0 = 0,
                const int32_t * dpos = nullptr);
// the indexer's top-K keys of each input as a 0/1 mask [T][ldk] (every key when there are at most K)
// (keep may be nullptr; idx [T][ldi]: the kept keys' list in key order too, cnt[t] of them)
void topk_mask(void * st, const float * sc, int T, int ldsc, int n0, int K, uint8_t * keep, int ldk,
               const int32_t * dpos = nullptr, int32_t * idx = nullptr, int32_t * cnt = nullptr, int ldi = 0);
// the attention over topk_mask's lists of kept keys: the scores in list order (sc[t][g][jj], ldsc >= ldi), softmax
// over cnt[t] of them in place, then out[t][h][:] = sum_jj p[t][h][jj] * V[idx[t][jj]][:]
void attn_qk_idx(void * st, const float * q, int T, int G, int Dm, const int8_t * K, const float * ks,
                 const int32_t * idx, const int32_t * cnt, int ldi, float * sc, int ldsc);
void attn_softmax_cnt(void * st, float * sc, int T, int H, int ldsc, const int32_t * cnt, float scale);
void attn_pv_idx(void * st, const float * p, int T, int H, int ldsc, const int32_t * idx, const int32_t * cnt, int ldi,
                 const int8_t * V, const float * vs, int D, float * out, float * part, int64_t part_floats);

// the routed experts: g[i] = x[rows[i]] (n values a row)
void gather_rows(void * st, const float * x, const int32_t * rows, int n_rows, int n, float * g);
// y[t] = sum_k w[t*k_ + k] * o[pos[t*k_ + k]] (n values a row), in k order
void combine_rows(void * st, const float * o, const int32_t * pos, const float * w, int T, int k_, int n, float * y);

// ---- the routed experts at decode (gpu/nc_kernels.cu, device routing; no host step)

// per input t: p = sigmoid(logit), the NU best of (bias_on_logits ? logit : p) + bias (ties: the lower id), their
// weights p / max(sum p, 2^-14) (norm) times scale; sel[t][k], wts[t][k] in ascending expert order
void route_topk(void * st, const float * logits, int T, int NE, int NU, const float * bias, bool bias_on_logits,
                bool norm, float scale, int32_t * sel, float * wts);
// u[t*NU + k][r] = relu(c*tanh((W_e . x[t]) / c))^2 with W_e = the rows at tab[sel[t][k]] (row_bytes rb)
void moe_up(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
            const float * x, int ldx, const int32_t * sel, int T, int NU, float c, float * u,
            void * codes = nullptr);
// y[t][r] = sum_k wts[t][k] * (W_e . u[t*NU + k]) with W_e = the rows at tab[sel[t][k]]
void moe_down(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
              const float * u, const int32_t * sel, const float * wts, int T, int NU, float * y,
              void * codes = nullptr);
bool moe_type_ok(uint32_t type);
// the down products through maya-qwen4moe's fast MoE GEMV (int8 codes of u at precision P, 1 or 2; codes: room for
// T * NU rows of moe_codes_floats(n_in, P)), when it takes the type
bool    moe_down_fast_ok(uint32_t type, uint64_t rb);
int64_t moe_codes_floats(int n_in, int P);
void    moe_down_fast(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
                      const float * u, const int32_t * sel, const float * wts, int T, int NU, float * y, float * codes,
                      int P);
// the device's PCI bus id ("0000:03:00.0"; "-" when the runtime does not say)
std::string pci_id(int device);
// y = W x at one input for Q3_K / Q4_K rows (false: not taken - another type or an unaligned x - nothing queued)
// scratch (device, x8_scratch_bytes(); nullptr: the float path): x quantized to int8 there first, the products in
// 4-weight integer dots; x_ready: the scratch holds this x already (an earlier call's quantization of it)
constexpr int k_x8_max = 16384;
// gemvn: 2 .. 8 inputs (rows of x at ldx) in one pass over the weights; scratch x8n_scratch_bytes(). False: not
// for this type or size
bool gemvn(void * st, uint32_t type, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
           int T, float * y, int ldy, void * scratch, bool x_ready = false, float relu_c = 0.0f, bool add_y = false);
// F32 router logits y[t][r] = W[r] . x[t] for T <= 8 inputs (the expert prefetch's prediction)
void router_f32(void * st, const float * w, int n_in, int n_out, const float * x, int T, float * y, int ldy);
// a decode step's missed experts (up rows in [hlo, hhi)) copied into the VRAM stage, slot j for pair j (< max_stage):
// lt is the layer's table (2 NE entries) with the copies' addresses (the expert kernels then read lt)
void stage_misses(void * st, const uint8_t * const * tab, const uint8_t ** lt, const int32_t * sel, int P, int NE,
                  const uint8_t * hlo, const uint8_t * hhi, uint8_t * stage, uint64_t sb, uint64_t up_off, uint64_t ub,
                  uint64_t db, int max_stage);
constexpr uint64_t x8n_scratch_bytes() { return 8ull * ((uint64_t) k_x8_max + 4 * (k_x8_max / 32) + 4 * (k_x8_max / 16)); }
constexpr uint64_t x8_scratch_bytes() { return (uint64_t) k_x8_max + 4 * (k_x8_max / 32) + 4 * (k_x8_max / 16); }
bool gemv1(void * st, uint32_t type, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, float * y,
           void * scratch = nullptr, bool x_ready = false, float relu_c = 0.0f, bool add_y = false);

// Fused multi-matrix Q8_0 GEMV/GEMVN for shared input x (e.g. 6 GDP projections or 4 MQA projections in one launch).
struct q8_pack_desc {
    int n_mats;
    int n_in;
    uint64_t rb;
    const uint8_t * w[6];
    float * y[6];
    int n_out[6];
    int ldy[6];
    int row_off[7];  // cumulative row offsets across the packed matrices
};
bool gemv_q8_pack(void * st, const q8_pack_desc & d, const float * x, int ldx, int T, void * scratch);

// Tiled RDNA2 high-TOPS sdot4 Q8_0 prefill GEMM (T > 8, 128x64 ping-pong LDS + optional fused relu_clamp^2 and add_y).
bool gemm_q8_0(void * st, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, int ldx, int T,
               float * y, int ldy, void * scratch, uint64_t scratch_bytes, bool x_ready = false,
               float relu_c = 0.0f, bool add_y = false);

// Exact pure-FP32 tiled 128x64 SGEMM for prefill (T > 8, e.g. FP32 MoE router gate_inp).
bool gemm_f32(void * st, const float * w, int n_in, int n_out, const float * x, int ldx, int T, float * y, int ldy);

// Quantize contiguous [n_rows x n_in] FP32 rows to Q8_0 (int8 xq + FP32 xd) in scratch for zero-gather MoE UP.
bool quant_q8_rows(void * st, const float * x, int n_rows, int n_in, void * scratch, uint64_t scratch_bytes);

// Tiled 128x64 v_perm_b32 + sdot4 MXFP4 grouped prefill GEMM:
//   - When out_q8 != nullptr (UP): reads xq/xd from x_scratch via optional row_idx, applies relu_clamp^2, and writes
//     quantized int8 (uq, ud) directly into out_q8 (eliminating gather_rows, FP32 intermediate VRAM traffic, and quant).
//   - When out_q8 == nullptr (DOWN): reads xq/xd directly from x_scratch (pre-quantized by UP) and writes FP32 y.
bool gemm_mxfp4_grouped(void * st, const uint8_t * const * experts, uint64_t rb, int n_in, int n_out, const float * x,
                        int gn, const int32_t * tiles, int n_tiles, float * y, int ldy, float relu_c, void * scratch,
                        uint64_t scratch_bytes);
bool gemm_mxfp4_grouped_q8(void * st, const uint8_t * const * experts, uint64_t rb, int n_in, int n_out,
                           const void * x_scratch, uint64_t xq_stride_bytes, const int32_t * row_idx,
                           const int32_t * tiles, int n_tiles, float * y_f32, int ldy, void * out_q8,
                           uint64_t out_q8_bytes, int gn, float relu_c, int tile_w = 64);
// Compute-queue (ACE) 128-bit vectorized copy between VRAM and mapped pinned host memory (bypasses SDMA contention).
void copy_ace(void * st, void * dst, const void * src, uint64_t n);
// tab[idx[i]] = val[i]
void table_set(void * st, const uint8_t ** tab, const int32_t * idx, const uint8_t * const * val, int n);

// GPU timestamps for the phase profile: a pool of events, recorded on the stream, read after a wait
void *  event_new();
void *  event_new_sync();               // an event for ordering only (no timestamp)
void *  stream_new();                   // another stream (the prompt's expert copies)
void    stream_wait(void * st, void * ev);
void    stream_sync(void * st);
int     stream_state(void * st);  // 1: idle, 0: work pending, < 0: an error
// out[t] = [a[t] ; b[t]] (rows of E and E floats)
void    concat_rows(void * st, const float * a, const float * b, int T, int E, float * out);
bool    event_done(void * ev);          // the event's last record has completed
void    event_sync(void * ev);          // wait on host until the event's last record has completed
void    event_record(void * st, void * ev);
float   event_ms(void * a, void * b);  // the time between two recorded, completed events

// host memory the device may read directly (DMA): pages of the mapped model file, registered read-only. Returns
// false (and leaves nothing registered) when the runtime refuses.
bool host_register(const void * p, uint64_t n);
// the device's address of registered host memory
const uint8_t * host_device_ptr(const void * p);
void host_unregister(const void * p);
// a copy from registered host memory to the device, queued on the stream
void copy_h2d(void * st, void * dst, const void * src, uint64_t n);

// the host stager's handshake: coherent mapped host memory, stream value waits and writes, a layer's routing
// published to the host (rows, then the flag), and a layer's table with the host's patch of staged experts
void * host_alloc_coherent(uint64_t n);
void   stream_wait_value(void * st, uint32_t * dptr, uint32_t v);   // until *dptr >= v
void * stream_new_high();
void   stream_write_value(void * st, uint32_t * dptr, uint32_t v);
void   publish_sel(void * st, const int32_t * sel, int P, int32_t * hsel_dev, uint32_t * hflag_dev, const uint32_t * tag);
// until *flag >= *tag (mod 2^32), at most timeout_ms: *ok = whether it got there (++*n_late when not)
void   wait_flag(void * st, const uint32_t * flag_dev, const uint32_t * tag, uint32_t * ok, uint32_t * n_late,
                 double timeout_ms);
// lt = tab, then patch_dev's entries when *ok
void   apply_patch(void * st, const uint8_t * const * tab, const uint8_t ** lt, int NE, const uint32_t * patch_dev,
                   const uint32_t * ok);

// runtime refusal-direction ablation: y[t] -= scale * dot(y[t], dir) * dir
void ablate_project(void * st, float * y, const float * dir, int T, int n, float scale);

}  // namespace gpu
}  // namespace nc
