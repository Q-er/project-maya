// Project Maya - nemochonk
//
// The GPU backend of NemoChonk (docs/nemochonk/SPEC.md) on one device: every weight but the routed experts in VRAM,
// the matrix products maya-qwen4moe's (q4_dev_ops::mm over the GGUF blocks), the rest NemoChonk's own kernels
// (gpu/nc_kernels.h). The routed experts live in a cache of VRAM slots, each one expert's up and down rows, filled
// from the mapped file through a pinned staging ring and evicted least recently used; the experts of the layer being
// run are never evicted, so the cache holds at least one layer's 512.
//
// The router's top-k runs on the host (the logits come back once per MoE layer): it decides what the cache uploads.
// So does the indexer's top-k past 2048 keys. Both are the CPU reference's selection, bit for bit in what they pick
// up to float ties. Activations, the K/V cache and the recurrent state are FP32.

#include <sys/mman.h>
#include <cerrno>
#include <cstring>
#include "nc_backend.h"
#include "nc_model.h"

#include "gpu/nc_kernels.h"

#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_quant.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4g_ctx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>

namespace nc {
namespace {

using q4::error;
using vecf = std::vector<float>;
namespace kg = nc::gpu;

std::string strf(const char * f, ...) {
    char    buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

vecf load_vec(const gguf_tensor * t) {
    vecf v((size_t) t->nelements());
    const int64_t n0 = t->ne[0];
    const uint64_t rb = q4::row_bytes(t->type, n0);
    for (int64_t r = 0; r < t->nrows(); ++r) {
        q4::dequantize_row(t->type, t->data + r * rb, v.data() + r * n0, n0);
    }
    return v;
}

// NC_PROF=1: the device is waited for at each phase's end and the phases' times are summed, printed at exit
enum { ph_embed, ph_hc, ph_gdp, ph_attn, ph_dense, ph_route, ph_upload, ph_experts, ph_shared, ph_head, ph_eup,
       ph_gmm, ph_gconv, ph_gscan, ph_n };
const char * const k_ph_name[ph_n] = {"embed", "hc", "gdp", "attn", "dense", "route", "upload", "experts", "shared",
                                      "head", "exp-up", "gdp-mm", "gdp-conv", "gdp-scan"};

constexpr int64_t k_lend_margin = 4096;     // a lent slot is free again when its sequence is this much shorter
constexpr int64_t k_chunk_def = 4096;      // inputs per step at most (NC_CHUNK)
constexpr int64_t k_isc_floats = 16 << 20;  // the indexer's score rows (64 MiB): the attention's input blocks fit it
constexpr int64_t k_score_floats = 32 << 20;  // the attention score buffer (128 MiB)
constexpr int64_t k_head_rows = 32;        // logits rows per output product
constexpr int     k_upd_cap = 4096;
constexpr int64_t k_pv_part = 2 << 20;     // the attention PV's key-split sums (8 MiB, covers 192 splits * 4096 floats)

// the attention cache: int8 rows, an FP32 scale each
struct dev_attn {
    int8_t * k = nullptr, * v = nullptr, * ik = nullptr;  // [n_ctx][D], [n_ctx][D], [n_ctx][ID]
    float *  ks = nullptr, * vs = nullptr, * iks = nullptr;  // [n_ctx]
};
struct dev_recr {
    float * conv = nullptr, * s = nullptr;  // [K-1][C], [h][d][d]
};
struct dev_seq {
    int64_t               n = 0;
    int                   kvset = -1;  // its K/V buffers: kv_sets_[kvset]
    std::vector<dev_attn> attn;
    std::vector<dev_recr> recr;
    float *               mtp_h = nullptr;  // the MTP block's h for the next pair: the final-normed row of input n - 1
};
struct dev_rp {
    int64_t               pos = 0;
    std::vector<dev_recr> recr;
    float *               mtp_h = nullptr;
};

class gpu_backend final : public q4::backend {
    struct dbufs;  // (below: the device buffers)

  public:
    gpu_backend(const model & m, const gpu_options & o) : m_(m), hp_(m.hp()), o_(o) {
        prof_ = std::getenv("NC_PROF") && std::atoi(std::getenv("NC_PROF")) > 0;
        prof_gpu_ = prof_ && std::atoi(std::getenv("NC_PROF")) == 2;
        q4::gpu_backend_options go;
        go.devices = {o.device};
        ops_ = q4::make_gpu_dev_ops(go);
        base_ = dynamic_cast<q4g_ops_base *>(ops_.get());
        if (!base_) {
            throw error("nemochonk gpu backend: the device ops are not the CUDA/HIP ones");
        }
        st_ = base_->stream(L_);
        // the fast GEMV (int8 activation codes) for the decode products; NC_FAST=0 keeps the canonical one
        fast_ = !std::getenv("NC_FAST") || std::atoi(std::getenv("NC_FAST")) != 0;
        if (auto * fb = dynamic_cast<q4_dev_fb *>(ops_.get())) {
            fb->reserve_fast(0, 8ull * 16384);
            fb->set_fast(fast_);
            fb->set_prompt_fast(fast_);
        } else {
            fast_ = false;
        }
        const q4_dev_info di = ops_->info(0);
        info_.name = di.backend;
        info_.n_vocab = hp_.n_vocab;
        info_.n_embd = hp_.n_embd;
        info_.n_ctx = o.n_ctx;
        info_.n_seq_max = o.n_seq_max;
        info_.n_threads = 1;
        info_.kv_type = "q8";
        info_.mtp = m.has_mtp() && !std::getenv("NC_NO_MTP");
        info_.fast_greedy_argmax = true;  // append(): argmax_out without logits_out is the device argmax
        const auto t0 = std::chrono::steady_clock::now();
        upload_weights();
        vb_weights_ = vram_used_;
        alloc_buffers();
        vb_act_ = vram_used_ - vb_weights_;
        register_experts();
        // what one sequence takes, then the expert slots in what is left
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                fixed_ += 4 * (hp_.conv_state_floats() + hp_.ssm_state_floats());
            } else {
                per_input_ += 2ull * hp_.head_dim + hp_.idx_dim + 3 * 4;
            }
        }
        if (mtp_on_) {
            fixed_ += 4ull * hp_.n_embd;
        }
        alloc_window();
        alloc_stage();
        alloc_kv_sets();
        const q4_dev_info d_pre = ops_->info(0);
        const int64_t def_stream = d_pre.mem_free > (10ull << 30) ? std::max<int64_t>(hp_.n_expert, 896) : hp_.n_expert;
        stream_n_ = std::getenv("NC_STREAM_SLOTS") ? std::max<int64_t>(hp_.n_expert, std::atoll(std::getenv("NC_STREAM_SLOTS")))
                                                   : def_stream;
        alloc_arena();
        const uint64_t seq_bytes = fixed_ * (uint64_t) o.n_seq_max;  // (the K/V sets: made above)
        const uint64_t kv_bytes = per_input_ * (uint64_t) o.n_ctx * (uint64_t) o.n_seq_max;
        // Restore points live in pinned host RAM (zero VRAM reservation, frees ~213 MiB = +67 expert slots).
        const uint64_t rp_bytes = 0;
        const q4_dev_info d2 = ops_->info(0);
        const uint64_t reserve = o.vram_reserve;
        const uint64_t want = seq_bytes + rp_bytes + reserve;
        if (d2.mem_free < want + 64ull * slot_bytes_) {
            throw error(strf("nemochonk gpu backend: %.2f GiB free after the weights, %.2f GiB needed for the "
                             "sequences, the reserve and one layer's experts",
                             d2.mem_free / 1073741824.0, (want + 64ull * slot_bytes_) / 1073741824.0));
        }
        uint64_t n_slots = (d2.mem_free - want) / slot_bytes_;
        n_slots = std::min<uint64_t>(n_slots, info_.experts_total);
        if (o.max_slots > 0) {
            n_slots = std::min<uint64_t>(n_slots, (uint64_t) std::max<int64_t>(o.max_slots, hp_.n_expert));
        }
        alloc_slots((int64_t) n_slots);
        vb_kv_ = kv_bytes + seq_bytes + rp_bytes;
        vb_pool_ = n_slots * slot_bytes_;
        if (direct_) {
            init_table();
            plan_lending();
            pf_init();
        }
        info_.experts_vram = (uint64_t) slots_total();
        info_.experts_ram = 0;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        info_.description = strf("%s %s, dense weights %.2f GiB in VRAM, %lld of %llu experts cached (%.2f GiB), "
                                 "%s uploads, %s products, FP32 activations, %.1f s to load; %lld more in the K/V's unused tail "
                                 "(%.2f GiB, lent until a conversation needs it) and %lld in the prompt arena (%.2f GiB, "
                                 "while no prompt runs)",
                                 di.backend.c_str(), di.name.c_str(), dense_dev_ / 1073741824.0, (long long) n_slots_,
                                 (unsigned long long) info_.experts_total, n_slots * slot_bytes_ / 1073741824.0,
                                 direct_ ? "direct" : "staged", fast_ ? "fast" : "canonical", secs,
                                 (long long) (lent_ptr_.size() - n_arena_), (lent_ptr_.size() - n_arena_) * slot_bytes_ / 1073741824.0,
                                 (long long) n_arena_, arena_bytes_ / 1073741824.0);
    }

    ~gpu_backend() override {
        hs_stop();
        if (hs_on_ && std::getenv("NC_HS_STATS")) {
            std::fprintf(stderr, "hstage: %llu misses, %llu prefetched (%.1f%%), %llu copies, %llu of them predicted, "
                         "%llu landed; %llu moves; %u layer waits timed out\n",
                         (unsigned long long) hs_miss_, (unsigned long long) hs_pfhit_,
                         100.0 * hs_pfhit_ / std::max<uint64_t>(1, hs_miss_), (unsigned long long) hs_copies_,
                         (unsigned long long) hs_pfcopies_, (unsigned long long) hs_landn_, (unsigned long long) uploads_,
                         hs_late_h_ ? *hs_late_h_ : 0u);
        }
        prof_flush();
        if (prof_) {
            double tot = 0;
            for (int i = 0; i < ph_n; ++i) {
                tot += prof_t_[i];
            }
            std::fprintf(stderr, "nemochonk gpu profile (%.2f s, %llu uploads):", tot, (unsigned long long) uploads_);
            for (int i = 0; i < ph_n; ++i) {
                std::fprintf(stderr, " %s %.3f", k_ph_name[i], prof_t_[i]);
            }
            std::fprintf(stderr, "\n");
        }
        try {
            ops_->sync(L_);
            for (const void * p : registered_) {
                kg::host_unregister(p);
            }
            for (auto & kv : seqs_) {
                free_seq(kv.second);
            }
            for (auto & kv : rps_) {
                free_recr(kv.second.recr, q4_mem::host_pinned);
                if (kv.second.mtp_h) {
                    ops_->release(0, kv.second.mtp_h, q4_mem::host_pinned);
                }
            }
            for (auto & a : allocs_) {
                ops_->release(0, a.first, a.second);
            }
        } catch (...) {
        }
    }

    const q4::backend_info & info() const override { return info_; }
    // the web app's map of the GPU (serve/gpu_map.py): what each part holds on the card, as maya-hy4's VRAM line
    std::string vram_line() const {
        const q4_dev_info d = ops_->info(0);
        return strf("VRAM dev=%d pci=%s total=%llu free=%llu weights=%llu kv=%llu kv_ram=0 act=%llu drafter=0 window=0 "
                    "pool=%llu helper=0 tail=0 borrow=0 vision=0 vision_own=0 prompt=0 tp=0 tp_n=1 slots=%lld ctx=%lld "
                    "kv_lent=%llu kv_lent_slots=%lld layers=0-%u",
                    o_.device, kg::pci_id(o_.device).c_str(), (unsigned long long) d.mem_total,
                    (unsigned long long) d.mem_free, (unsigned long long) vb_weights_, (unsigned long long) vb_kv_,
                    (unsigned long long) vb_act_, (unsigned long long) vb_pool_, (long long) n_slots_,
                    (long long) o_.n_ctx, (unsigned long long) (lent_ptr_.size() * slot_bytes_),
                    (long long) lent_ptr_.size(), hp_.n_layer - 1);
    }
    q4::backend_memory memory() const override {
        q4::backend_memory r;
        r.weights = m_.expert_bytes() + m_.dense_bytes();
        r.state_per_seq = fixed_;
        r.kv_per_input = per_input_;
        for (const auto & kv : seqs_) {
            r.sequences += fixed_ + per_input_ * kv.second.n;
        }
        r.restore_points = fixed_ * rps_.size();
        r.vram_used = vram_used_;
        r.ram_used = staging_bytes_;
        return r;
    }
    q4::backend_counters counters() const override { return counters_; }

    int32_t seq_new() override {
        if ((int32_t) seqs_.size() >= info_.n_seq_max) {
            throw error(strf("no room for another sequence (%d exist)", info_.n_seq_max));
        }
        int32_t id = 0;
        while (seqs_.count(id)) {
            ++id;
        }
        dev_seq & s = seqs_[id];
        s.attn.assign(hp_.n_all(), {});
        s.recr.assign(hp_.n_all(), {});
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                s.recr[il] = new_recr();
            }
        }
        // a free K/V set (made at the start: lent to experts while its tail is unused)
        for (size_t q = 0; q < kv_owner_.size(); ++q) {
            if (kv_owner_[q] < 0) {
                kv_owner_[q] = id;
                s.kvset = (int) q;
                s.attn = kv_sets_[q];
                break;
            }
        }
        if (s.kvset < 0) {
            seqs_.erase(id);
            throw error("no K/V set free for another sequence");
        }
        if (mtp_on_) {
            s.mtp_h = (float *) ops_->alloc(0, 4ull * hp_.n_embd, q4_mem::device);
        }
        clear(s);
        return id;
    }
    void seq_free(int32_t sid) override {
        auto it = seqs_.find(sid);
        if (it == seqs_.end()) {
            return;
        }
        dev_seq s = std::move(it->second);
        seqs_.erase(it);
        try {
            ops_->sync(L_);
        } catch (...) {
        }
        try {
            drop_graphs(s);
        } catch (...) {
        }
        try {
            free_seq(s);
        } catch (...) {
        }
    }
    void seq_clear(int32_t sid) override { clear(at(sid)); }
    void seq_copy(int32_t src, int32_t dst) override {
        if (src == dst) {
            return;
        }
        const dev_seq & a = at(src);
        dev_seq & b = at(dst);
        reclaim(b.kvset, a.n);
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                copy_recr(a.recr[il], b.recr[il]);
            } else {
                ops_->copy(L_, b.attn[il].k, a.attn[il].k, (uint64_t) a.n * hp_.head_dim);
                ops_->copy(L_, b.attn[il].v, a.attn[il].v, (uint64_t) a.n * hp_.head_dim);
                ops_->copy(L_, b.attn[il].ik, a.attn[il].ik, (uint64_t) a.n * hp_.idx_dim);
                ops_->copy(L_, b.attn[il].ks, a.attn[il].ks, 4ull * a.n);
                ops_->copy(L_, b.attn[il].vs, a.attn[il].vs, 4ull * a.n);
                ops_->copy(L_, b.attn[il].iks, a.attn[il].iks, 4ull * a.n);
            }
        }
        if (a.mtp_h && b.mtp_h) {
            ops_->copy(L_, b.mtp_h, a.mtp_h, 4ull * hp_.n_embd);
        }
        b.n = a.n;
    }
    int64_t seq_len(int32_t sid) const override { return at(sid).n; }

    q4::append_result append(int32_t sid, const q4::seq_input & in, const q4::append_options & opt) override {
        dev_seq & s = at(sid);
        if (in.n <= 0 || !in.tokens) {
            throw error("append: the nemochonk backend takes tokens only");
        }
        if (s.n + in.n > info_.n_ctx) {
            throw error(strf("append: %lld inputs do not fit the context of %lld", (long long) (s.n + in.n),
                             (long long) info_.n_ctx));
        }
        for (int64_t i = 0; i < in.n; ++i) {
            if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= hp_.n_vocab) {
                throw error(strf("append: token id %d is outside the vocabulary", in.tokens[i]));
            }
        }
        q4::append_result res;
        const int64_t chunk = opt.chunk > 0 ? std::min<int64_t>(opt.chunk, k_chunk) : k_chunk;
        win_seq_ = -1;
        if (opt.verify_window) {
            if (in.n > info_.verify_window || in.n < 2 || !opt.snap_at.empty()) {
                throw error(strf("append: a verify window takes 2 .. %d inputs", info_.verify_window));
            }
            verify_ = true;
            win_seq_ = sid;
            win_n0_ = s.n;
            win_T_ = in.n;
        }
        struct verify_off {
            bool & v;
            ~verify_off() { v = false; }
        } vo{verify_};
        const int64_t n0 = s.n;
        vecf rows;
        am_only_ = opt.argmax_out && !opt.logits_out && !std::getenv("NC_NO_DEVARGMAX");
        am_rows_.clear();
        struct am_off {
            bool & v;
            ~am_off() { v = false; }
        } amo{am_only_};
        int64_t done = 0;
        size_t  snap = 0;
        // Keep the prompt arena's warm experts intact across short follow-up turns (T = 9..small_pp_) by stepping
        // in b_small_ micro-batches instead of evicting 1,142 experts for a handful of new tokens.
        static const int64_t small_pp = std::getenv("NC_SMALL_PP") ? std::atoll(std::getenv("NC_SMALL_PP")) : 48;
        const bool keep_arena = direct_ && !arena_busy_ && n_arena_ > 0 && small_pp > small_T_ &&
                                in.n > small_T_ && in.n <= small_pp && opt.logits != q4::logits_mode::all;
        const int64_t eff_chunk = keep_arena ? small_T_ : chunk;
        while (done < in.n) {
            int64_t step = std::min(eff_chunk, in.n - done);
            if (snap < opt.snap_at.size()) {
                step = std::min(step, opt.snap_at[snap] - (n0 + done));
            }
            const bool want_all  = opt.logits == q4::logits_mode::all;
            const bool want_last = opt.logits == q4::logits_mode::last && done + step == in.n;
            forward(s, in.tokens + done, step, want_all ? 2 : want_last ? 1 : 0, rows);
            done += step;
            counters_.inputs += step;
            while (snap < opt.snap_at.size() && opt.snap_at[snap] == n0 + done) {
                res.snaps.push_back(rp_take(sid));
                ++snap;
            }
            if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                break;
            }
        }
        res.n_done = done;
        if (done == in.n && am_only_) {
            *opt.argmax_out = am_rows_;
        }
        if (done == in.n && !am_only_ && opt.argmax_out && !opt.logits_out) {
            const int64_t nv = hp_.n_vocab, nr = (int64_t) rows.size() / nv;
            opt.argmax_out->resize((size_t) nr);
            for (int64_t r = 0; r < nr; ++r) {
                const float * p = rows.data() + r * nv;
                (*opt.argmax_out)[(size_t) r] = (int32_t) (std::max_element(p, p + nv) - p);
            }
        }
        if (done == in.n && opt.logits_out) {
            *opt.logits_out = std::move(rows);
            if (opt.argmax_out) {
                const int64_t nv = hp_.n_vocab, nr = (int64_t) opt.logits_out->size() / nv;
                opt.argmax_out->resize((size_t) nr);
                for (int64_t r = 0; r < nr; ++r) {
                    const float * p = opt.logits_out->data() + r * nv;
                    (*opt.argmax_out)[(size_t) r] = (int32_t) (std::max_element(p, p + nv) - p);
                }
            }
        }
        if (opt.top_out) {
            opt.top_out->clear();
        }
        return res;
    }

    q4::restore_point rp_take(int32_t sid) override {
        const dev_seq & s = at(sid);
        int32_t id = 0;
        while (rps_.count(id)) {
            ++id;
        }
        dev_rp & p = rps_[id];
        p.pos = s.n;
        p.recr.assign(hp_.n_all(), {});
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                p.recr[il] = new_recr(q4_mem::host_pinned);
                copy_recr(s.recr[il], p.recr[il]);
            }
        }
        if (s.mtp_h) {
            p.mtp_h = (float *) ops_->alloc(0, 4ull * hp_.n_embd, q4_mem::host_pinned);
            ops_->copy(L_, p.mtp_h, s.mtp_h, 4ull * hp_.n_embd);
        }
        q4::restore_point r;
        r.id = id;
        r.pos = s.n;
        r.bytes = fixed_;
        return r;
    }
    void rp_free(int32_t rp) override {
        const auto it = rps_.find(rp);
        if (it != rps_.end()) {
            static const bool hdbg = std::getenv("NC_HS_DEBUG") != nullptr;
            const double ms0 = hdbg ? hs_ms() : 0.0;
            hs_note(7, rp, 0, 0);
            wsync(7);
            if (hdbg && hs_ms() - ms0 > 20.0) {
                std::fprintf(stderr, "[hs] %.1f rp_free sync took %.1f ms (late %u)\n", hs_ms(), hs_ms() - ms0,
                             hs_late_h_ ? *hs_late_h_ : 0u);
            }
            free_recr(it->second.recr, q4_mem::host_pinned);
            if (it->second.mtp_h) {
                ops_->release(0, it->second.mtp_h, q4_mem::host_pinned);
            }
            rps_.erase(it);
        }
    }
    void seq_restore(int32_t sid, int32_t rp) override {
        dev_seq & s = at(sid);
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error(strf("restore: no restore point %d", rp));
        }
        if (s.n < it->second.pos) {
            throw error("restore: the sequence is shorter than the restore point");
        }
        s.n = it->second.pos;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                copy_recr(it->second.recr[il], s.recr[il]);
            }
        }
        if (it->second.mtp_h && s.mtp_h) {
            ops_->copy(L_, s.mtp_h, it->second.mtp_h, 4ull * hp_.n_embd);
        }
    }

    // ---- state as bytes (kept conversations in host RAM; our own layout "NCS1"/"NCR1", not STATE.md's) ----------
    bool state_io() const override { return true; }

    // one sequence: header, the recurrent states of every linear layer, the attention rows [0, n) of every MQA
    // layer (int8 K, V, indexer keys + their float scales), the MTP hidden row
    void seq_write(int32_t sid, std::vector<uint8_t> & out) const override {
        const dev_seq & s = at(sid);
        const uint64_t n = (uint64_t) s.n, D = hp_.head_dim, ID = hp_.idx_dim;
        const uint64_t rb = 4ull * (hp_.conv_state_floats() + hp_.ssm_state_floats());
        const uint64_t ab = n * (2 * D + ID + 12);
        uint64_t total = 8 * 8;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            total += hp_.is_recr(il) ? rb : ab;
        }
        total += s.mtp_h ? 4ull * hp_.n_embd : 0;
        const size_t base = out.size();
        out.resize(base + total);
        uint8_t * w = out.data() + base;
        const uint64_t head[8] = {0x3153434eull /* "NCS1" */, n, hp_.n_all(), D, ID,
                                  (uint64_t) hp_.conv_state_floats(), (uint64_t) hp_.ssm_state_floats(),
                                  s.mtp_h ? 1ull : 0ull};
        std::memcpy(w, head, sizeof head);
        w += sizeof head;
        const_cast<gpu_backend *>(this)->hs_note(9, (int) n, 0, 0);
        const_cast<gpu_backend *>(this)->wsync(9);
        auto get = [&](const void * dev, uint64_t bytes) {
            if (bytes) {
                ops_->copy(L_, w, dev, bytes);
            }
            w += bytes;
        };
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                get(s.recr[il].conv, 4ull * hp_.conv_state_floats());
                get(s.recr[il].s, 4ull * hp_.ssm_state_floats());
            } else {
                get(s.attn[il].k, n * D);
                get(s.attn[il].v, n * D);
                get(s.attn[il].ik, n * ID);
                get(s.attn[il].ks, 4 * n);
                get(s.attn[il].vs, 4 * n);
                get(s.attn[il].iks, 4 * n);
            }
        }
        if (s.mtp_h) {
            get(s.mtp_h, 4ull * hp_.n_embd);
        }
        ops_->sync(L_);
    }
    void seq_read(int32_t sid, const uint8_t * data, size_t len) override {
        dev_seq & s = at(sid);
        uint64_t head[8];
        if (len < sizeof head) {
            throw error("state: cut short");
        }
        std::memcpy(head, data, sizeof head);
        const uint64_t n = head[1], D = hp_.head_dim, ID = hp_.idx_dim;
        if (head[0] != 0x3153434eull || head[2] != hp_.n_all() || head[3] != D || head[4] != ID ||
            head[5] != (uint64_t) hp_.conv_state_floats() || head[6] != (uint64_t) hp_.ssm_state_floats() ||
            head[7] != (s.mtp_h ? 1ull : 0ull)) {
            throw error("state: another model's or another layout");
        }
        if (n > (uint64_t) info_.n_ctx) {
            throw error("state: holds more inputs than the context");
        }
        const uint64_t rb = 4ull * (hp_.conv_state_floats() + hp_.ssm_state_floats());
        const uint64_t ab = n * (2 * D + ID + 12);
        uint64_t total = sizeof head;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            total += hp_.is_recr(il) ? rb : ab;
        }
        total += s.mtp_h ? 4ull * hp_.n_embd : 0;
        if (total != len) {
            throw error("state: wrong length");
        }
        ops_->sync(L_);
        reclaim(s.kvset, (int64_t) n);
        const uint8_t * r = data + sizeof head;
        auto put = [&](void * dev, uint64_t bytes) {
            if (bytes) {
                ops_->copy(L_, dev, r, bytes);
            }
            r += bytes;
        };
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                put(s.recr[il].conv, 4ull * hp_.conv_state_floats());
                put(s.recr[il].s, 4ull * hp_.ssm_state_floats());
            } else {
                put(s.attn[il].k, n * D);
                put(s.attn[il].v, n * D);
                put(s.attn[il].ik, n * ID);
                put(s.attn[il].ks, 4 * n);
                put(s.attn[il].vs, 4 * n);
                put(s.attn[il].iks, 4 * n);
            }
        }
        if (s.mtp_h) {
            put(s.mtp_h, 4ull * hp_.n_embd);
        }
        ops_->sync(L_);
        s.n = (int64_t) n;
    }
    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error(strf("no restore point %d", rp));
        }
        const dev_rp & p = it->second;
        const uint64_t head[4] = {0x3152434eull /* "NCR1" */, (uint64_t) p.pos, (uint64_t) hp_.conv_state_floats(),
                                  (uint64_t) hp_.ssm_state_floats() | (p.mtp_h ? (1ull << 63) : 0)};
        ops_->sync(L_);
        auto put = [&](const void * src, uint64_t bytes) {
            const size_t o = out.size();
            out.resize(o + bytes);
            std::memcpy(out.data() + o, src, bytes);
        };
        put(head, sizeof head);
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                put(p.recr[il].conv, 4ull * hp_.conv_state_floats());
                put(p.recr[il].s, 4ull * hp_.ssm_state_floats());
            }
        }
        if (p.mtp_h) {
            put(p.mtp_h, 4ull * hp_.n_embd);
        }
    }
    q4::restore_point rp_read(const uint8_t * data, size_t len) override {
        uint64_t head[4];
        if (len < sizeof head) {
            throw error("restore point: cut short");
        }
        std::memcpy(head, data, sizeof head);
        const bool has_h = (head[3] >> 63) != 0;
        uint64_t need = sizeof head + (has_h ? 4ull * hp_.n_embd : 0);
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            need += hp_.is_recr(il) ? 4ull * (hp_.conv_state_floats() + hp_.ssm_state_floats()) : 0;
        }
        if (head[0] != 0x3152434eull || head[2] != (uint64_t) hp_.conv_state_floats() ||
            (head[3] & ~(1ull << 63)) != (uint64_t) hp_.ssm_state_floats() || has_h != mtp_on_ || need != len ||
            (int64_t) head[1] <= 0) {
            throw error("restore point: damaged or another model's");
        }
        int32_t id = 0;
        while (rps_.count(id)) {
            ++id;
        }
        dev_rp & p = rps_[id];
        p.pos = (int64_t) head[1];
        p.recr.assign(hp_.n_all(), {});
        const uint8_t * r = data + sizeof head;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                p.recr[il] = new_recr(q4_mem::host_pinned);
                std::memcpy(p.recr[il].conv, r, 4ull * hp_.conv_state_floats());
                r += 4ull * hp_.conv_state_floats();
                std::memcpy(p.recr[il].s, r, 4ull * hp_.ssm_state_floats());
                r += 4ull * hp_.ssm_state_floats();
            }
        }
        if (has_h) {
            p.mtp_h = (float *) ops_->alloc(0, 4ull * hp_.n_embd, q4_mem::host_pinned);
            std::memcpy(p.mtp_h, r, 4ull * hp_.n_embd);
        }
        q4::restore_point rr;
        rr.id = id;
        rr.pos = p.pos;
        rr.bytes = fixed_;
        return rr;
    }

    void window_keep(int32_t sid, int64_t len) override {
        dev_seq & s = at(sid);
        if (sid != win_seq_ || s.n != win_n0_ + win_T_ || len <= win_n0_ || len > s.n) {
            throw error(strf("window_keep: %lld is not inside the last verify window", (long long) len));
        }
        const int64_t keep = len - win_n0_;
        if (keep < win_T_) {
            const int64_t h = hp_.ssm_heads, dd = hp_.ssm_state, v = hp_.ssm_v();
            for (uint32_t il = 0; il < hp_.n_layer; ++il) {
                if (hp_.is_recr(il)) {
                    kg::gdp_hist_restore(st_, win_s_[il] + (size_t) (keep - 1) * h * dd * v, s.recr[il].s, (int) h,
                                         (int) dd, (int) v);
                    kg::conv_rebuild(st_, win_conv_[il], win_x_[il], (int) keep, (int) hp_.ssm_channels(),
                                     (int) hp_.ssm_conv, s.recr[il].conv);
                }
            }
            if (s.mtp_h) {
                ops_->copy(L_, s.mtp_h, win_h_ + (keep - 1) * hp_.n_embd, 4ull * hp_.n_embd);
            }
            s.n = len;
        }
        win_seq_ = -1;
        if (mtpt_) {
            const auto tw = std::chrono::steady_clock::now();
            ops_->sync(L_);
            mtpt_wk_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        }
    }

  private:
    // ---- weights

    struct dsmall {
        float *attn_norm = nullptr, *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix = nullptr;
        float *conv1d = nullptr, *ssm_a = nullptr, *dt_b = nullptr, *ssm_norm = nullptr;
        float *iqn = nullptr, *iqb = nullptr, *ikn = nullptr, *ikb = nullptr;
        float *ffn_norm = nullptr, *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix = nullptr;
        float *hc_moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr;
        vecf   probs_b;  // the router bias, on the host (the top-k of a prompt step is the host's)
        float * probs_b_dev = nullptr;  // and on the device (a decode step's)
    };
    struct dlayer {
        q4_wdesc wq, wk, wv, wo, wg, beta, alpha;
        q4_wdesc idx_q_b, idx_k, idx_proj;
        q4_wdesc ffn_up, ffn_down;
        q4_wdesc gate_inp, latent_down, latent_up, up_sh, down_sh;
        const gguf_tensor * up_exps = nullptr, * down_exps = nullptr;
    };

    void * dalloc(uint64_t bytes, q4_mem kind = q4_mem::device) {
        void * p = ops_->alloc(0, bytes, kind);
        allocs_.push_back({p, kind});
        if (kind == q4_mem::device) {
            vram_used_ += bytes;
        }
        return p;
    }
    float * dfloats(uint64_t n) { return (float *) dalloc(4 * n); }

    float * up_vec(const gguf_tensor * t) {
        if (!t) {
            return nullptr;
        }
        const vecf v = load_vec(t);
        float * d = dfloats(v.size());
        ops_->copy(L_, d, v.data(), 4 * v.size());
        dense_dev_ += 4 * v.size();
        return d;
    }
    float * up_floats(const vecf & v) {
        float * d = dfloats(v.size());
        ops_->copy(L_, d, v.data(), 4 * v.size());
        return d;
    }
    q4_wdesc up_w(const gguf_tensor * t) {
        q4_wdesc w;
        if (!t) {
            return w;
        }
        w.type = t->type;
        w.n_in = (int32_t) t->ne[0];
        w.n_out = (int32_t) t->ne[1];
        w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
        const uint64_t bytes = w.row_bytes * (uint64_t) t->ne[1];
        uint8_t * d = (uint8_t *) dalloc(bytes);
        // through the staging buffer in pieces: a copy from the mapped file would be a pageable one
        for (uint64_t off = 0; off < bytes; off += staging_bytes_) {
            const uint64_t n = std::min(staging_bytes_, bytes - off);
            ops_->sync(L_);
            std::memcpy(staging_, t->data + off, n);
            ops_->copy(L_, d + off, staging_, n);
        }
        w.data = d;
        dense_dev_ += bytes;
        return w;
    }

    void upload_weights() {
        staging_bytes_ = 64ull << 20;
        staging_ = (uint8_t *) dalloc(staging_bytes_, q4_mem::host_pinned);
        // Optional runtime refusal-direction ablation (--ablate FILE or NC_ABLATE env)
        {
            std::string ap = o_.ablate_path;
            if (ap.empty()) {
                if (const char * ev = std::getenv("NC_ABLATE"); ev && *ev) { ap = ev; }
            }
            if (!ap.empty()) {
                auto af = q4::gguf_model_file::open(ap);
                std::string arch;
                if (!af->get("general.architecture", arch) || arch != "controlvector") {
                    throw error(ap + ": not a controlvector GGUF");
                }
                const gguf_tensor * dt = nullptr;
                for (const gguf_tensor & t : af->tensors()) {
                    if (t.name.rfind("direction.", 0) == 0 && t.type == (uint32_t) q4::T_F32 &&
                        (int64_t) t.nelements() == (int64_t) hp_.n_embd && t.data != nullptr) {
                        dt = &t;
                        break;
                    }
                }
                if (!dt) {
                    throw error(ap + ": no valid F32 direction.<l> tensor of length " + std::to_string(hp_.n_embd));
                }
                float sc = o_.ablate_scale;
                if (!(sc > 0.0f)) {
                    if (const char * sev = std::getenv("NC_ABLATE_SCALE"); sev && *sev) { sc = std::strtof(sev, nullptr); }
                }
                if (!(sc > 0.0f)) {
                    sc = 1.0f;
                    float fs = 0.0f;
                    if (af->get("maya.ablate.scale", fs) && fs > 0.0f) { sc = fs; }
                }
                const float * src = reinterpret_cast<const float *>(dt->data);
                double ss = 0.0;
                for (uint32_t j = 0; j < hp_.n_embd; ++j) { ss += (double) src[j] * (double) src[j]; }
                const double inv = (ss > 0.0) ? (1.0 / std::sqrt(ss)) : 0.0;
                std::vector<float> norm_dir(hp_.n_embd);
                for (uint32_t j = 0; j < hp_.n_embd; ++j) { norm_dir[j] = (float) ((double) src[j] * inv); }
                const uint64_t nbytes = (uint64_t) hp_.n_embd * sizeof(float);
                ablate_dir_ = (float *) dalloc(nbytes, q4_mem::device);
                ops_->sync(L_);
                std::memcpy(staging_, norm_dir.data(), nbytes);
                ops_->copy(L_, ablate_dir_, staging_, nbytes);
                ops_->sync(L_);
                ablate_scale_ = sc;
                std::fprintf(stderr, "maya-nemochonk: refusal direction ablate:0-%u from %s, scale %.2f\n",
                             hp_.n_layer - 1, ap.c_str(), ablate_scale_);
            }
        }
        const auto & L = m_.layers();
        sm_.resize(L.size());
        dl_.resize(L.size());
        for (size_t il = 0; il < L.size(); ++il) {
            const layer & l = L[il];
            dsmall & s = sm_[il];
            dlayer & d = dl_[il];
            s.attn_norm = up_vec(l.attn_norm);
            s.hc_attn_read = up_vec(l.hc_attn_read);
            s.hc_attn_write = up_vec(l.hc_attn_write);
            s.hc_attn_mix = up_vec(l.hc_attn_mix);
            d.wq = up_w(l.wq);
            d.wk = up_w(l.wk);
            d.wv = up_w(l.wv);
            d.wo = up_w(l.wo);
            if (hp_.is_recr((uint32_t) il)) {
                s.conv1d = up_vec(l.ssm_conv1d);
                s.ssm_a = up_vec(l.ssm_a);
                s.dt_b = up_vec(l.ssm_dt_b);
                s.ssm_norm = up_vec(l.ssm_norm);
                d.wg = up_w(l.wg);
                d.beta = up_w(l.ssm_beta);
                d.alpha = up_w(l.ssm_alpha);
            } else {
                s.iqn = up_vec(l.idx_q_norm);
                s.iqb = up_vec(l.idx_q_norm_b);
                s.ikn = up_vec(l.idx_k_norm);
                s.ikb = up_vec(l.idx_k_norm_b);
                d.idx_q_b = up_w(l.idx_q_b);
                d.idx_k = up_w(l.idx_k);
                d.idx_proj = up_w(l.idx_proj);
            }
            if (l.ffn_norm) {
                s.ffn_norm = up_vec(l.ffn_norm);
                s.hc_ffn_read = up_vec(l.hc_ffn_read);
                s.hc_ffn_write = up_vec(l.hc_ffn_write);
                s.hc_ffn_mix = up_vec(l.hc_ffn_mix);
            }
            d.ffn_up = up_w(l.ffn_up);
            d.ffn_down = up_w(l.ffn_down);
            if (l.up_exps) {
                s.hc_moe_read = up_vec(l.hc_moe_read);
                s.pre_exp_norm = up_vec(l.ffn_pre_exp_norm);
                s.routed_norm = up_vec(l.routed_norm);
                s.probs_b = load_vec(l.exp_probs_b);
                s.probs_b_dev = up_floats(s.probs_b);
                d.gate_inp = up_w(l.gate_inp);
                d.latent_down = up_w(l.latent_down);
                d.latent_up = up_w(l.latent_up);
                d.up_sh = up_w(l.up_shexp);
                d.down_sh = up_w(l.down_shexp);
                d.up_exps = l.up_exps;
                d.down_exps = l.down_exps;
                info_.experts_total += hp_.n_expert;
                const uint64_t ub = q4::row_bytes(l.up_exps->type, l.up_exps->ne[0]) * (uint64_t) l.up_exps->ne[1];
                const uint64_t db =
                    q4::row_bytes(l.down_exps->type, l.down_exps->ne[0]) * (uint64_t) l.down_exps->ne[1];
                up_off_ = 0;
                slot_bytes_ = std::max<uint64_t>(slot_bytes_, ((ub + 255) & ~255ull) + db);
                max_up_bytes_ = std::max<uint64_t>(max_up_bytes_, (ub + 255) & ~255ull);
            }
        }
        if (m_.has_mtp()) {
            mtp_on_ = !std::getenv("NC_NO_MTP");
            mtp_ne_ = up_vec(m_.mtp_norm_e());
            mtp_nh_ = up_vec(m_.mtp_norm_h());
            mtp_eh_ = up_w(m_.mtp_eh_proj());
            mtp_on_norm_ = up_vec(m_.mtp_out_norm());
        }
        out_norm_ = up_vec(m_.output_norm());
        head_read_ = up_vec(m_.hc_head_read());
        out_ = up_w(m_.output());
        ones_ = up_floats(vecf(4096, 1.0f));
        ops_->sync(L_);
    }

    // the expert tensors' pages registered with the device: uploads are then one DMA each, no staging copy
    void register_experts() {
        if (std::getenv("NC_REGISTER") && std::atoi(std::getenv("NC_REGISTER")) == 0) {
            return;
        }
        const uint64_t pg = 4096;
        struct span {
            uint64_t a, e;
            const uint8_t * dev = nullptr;
        };
        std::vector<std::pair<const gguf_tensor *, std::pair<uint64_t, uint64_t>>> items;
        for (const dlayer & d : dl_) {
            for (const gguf_tensor * t : {d.up_exps, d.down_exps}) {
                if (!t) {
                    continue;
                }
                const uint64_t a = (uint64_t) (uintptr_t) t->data & ~(pg - 1);
                const uint64_t bytes = q4::row_bytes(t->type, t->ne[0]) * (uint64_t) t->ne[1] * (uint64_t) t->ne[2];
                const uint64_t e = ((uint64_t) (uintptr_t) t->data + bytes + pg - 1) & ~(pg - 1);
                items.push_back({t, {a, e}});
            }
        }
        // Merge overlapping/adjacent page-aligned ranges so ROCm hipHostRegister never sees duplicate pages.
        std::vector<span> spans;
        for (const auto & it : items) {
            spans.push_back({it.second.first, it.second.second, nullptr});
        }
        std::sort(spans.begin(), spans.end(), [](const span & x, const span & y) { return x.a < y.a; });
        std::vector<span> merged;
        for (const span & s : spans) {
            if (!merged.empty() && s.a <= merged.back().e) {
                merged.back().e = std::max(merged.back().e, s.e);
            } else {
                merged.push_back(s);
            }
        }
        bool ok = true;
        // the pages locked first (NC_MLOCK=0: not): a registered page the kernel swaps out or moves stops every
        // queue of the process until the whole registration is checked again (KFD userptr eviction - seconds
        // under memory pressure)
        static const bool lock = !std::getenv("NC_MLOCK") || std::atoi(std::getenv("NC_MLOCK")) != 0;
        if (lock) {
            uint64_t locked = 0;
            for (const span & s : merged) {
                if (mlock((const void *) (uintptr_t) s.a, s.e - s.a) == 0) {
                    locked += s.e - s.a;
                } else {
                    std::fprintf(stderr, "nemochonk gpu backend: mlock of %.1f MiB of expert pages failed: %s\n",
                                 (s.e - s.a) / 1048576.0, std::strerror(errno));
                }
            }
            std::fprintf(stderr, "nemochonk gpu backend: %.1f GiB of expert pages locked in RAM\n",
                         locked / 1073741824.0);
        }
        for (span & s : merged) {
            if (kg::host_register((const void *) (uintptr_t) s.a, s.e - s.a)) {
                registered_.push_back((const void *) (uintptr_t) s.a);
                s.dev = kg::host_device_ptr((const void *) (uintptr_t) s.a);
            } else {
                ok = false;
                break;
            }
        }
        if (ok) {
            for (const auto & it : items) {
                const uint64_t ta = (uint64_t) (uintptr_t) it.first->data;
                for (const span & s : merged) {
                    if (ta >= s.a && ta < s.e) {
                        hdev_[it.first] = s.dev + (ta - s.a);
                        break;
                    }
                }
            }
        }
        if (!ok) {
            for (const void * p : registered_) {
                kg::host_unregister(p);
            }
            registered_.clear();
            std::fprintf(stderr, "nemochonk gpu backend: the expert pages could not be registered; uploads are staged\n");
        } else {
            direct_ = true;
        }
    }

    // the expert table (direct uploads): every expert's up and down rows at their device address - a VRAM slot, or
    // the registered file pages the device reads over the bus. All start in RAM; manage() moves them.
    void init_table() {
        const int64_t NE = hp_.n_expert;
        htab_.assign((size_t) hp_.n_all() * 2 * NE, nullptr);
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            const dlayer & d = dl_[il];
            if (!d.up_exps) {
                continue;
            }
            for (int64_t e = 0; e < NE; ++e) {
                htab_[(size_t) il * 2 * NE + e] = host_rows(il, (int32_t) e, true);
                htab_[(size_t) il * 2 * NE + NE + e] = host_rows(il, (int32_t) e, false);
            }
        }
        if (std::getenv("NC_FAKEHIT")) {
            // timing only (wrong output): every expert's rows in some VRAM slot, nothing moves
            fakehit_ = true;
            for (size_t k = 0; k < htab_.size() / 2; ++k) {
                const uint32_t il = (uint32_t) (k / NE);
                uint8_t * p = slots_ + (uint64_t) (k % (uint64_t) n_slots_) * slot_bytes_;
                htab_[(size_t) il * 2 * NE + k % NE] = p;
                htab_[(size_t) il * 2 * NE + NE + k % NE] = p + max_up_bytes_;
            }
        }
        ops_->copy(L_, b_.etab, htab_.data(), 8 * htab_.size());
        score_.assign((size_t) hp_.n_all() * NE, 0.0f);
        used_step_.assign((size_t) hp_.n_all() * NE, 0);
        adapt_ = std::getenv("NC_ADAPT") ? std::atoi(std::getenv("NC_ADAPT")) : 32;
        adapt_pp_ = std::getenv("NC_ADAPT_PP") ? std::atoi(std::getenv("NC_ADAPT_PP")) : 512;
    }
    uint64_t up_bytes(uint32_t il) const {
        const gguf_tensor * t = dl_[il].up_exps;
        return q4::row_bytes(t->type, t->ne[0]) * (uint64_t) t->ne[1];
    }
    uint64_t down_bytes(uint32_t il) const {
        const gguf_tensor * t = dl_[il].down_exps;
        return q4::row_bytes(t->type, t->ne[0]) * (uint64_t) t->ne[1];
    }
    const uint8_t * host_rows(uint32_t il, int32_t e, bool up) const {
        const gguf_tensor * t = up ? dl_[il].up_exps : dl_[il].down_exps;
        return hdev_.at(t) + (uint64_t) e * (up ? up_bytes(il) : down_bytes(il));
    }

    // a use of expert e of layer il by n inputs in this step: the score (weighted), and the counters (resident or not)
    void note_use(uint32_t il, int32_t e, int n, float w = 1.0f) {
        const size_t key = (size_t) il * hp_.n_expert + e;
        if (mtp_on_ && il == hp_.n_layer && mtp_boost_ > 1.0f) {
            w *= mtp_boost_;
        }
        score_[key] += (float) n * w;
        used_step_[key] = step_;
        counters_.expert_lookups += (uint64_t) n;
        if (slot_of_[key] >= 0) {
            counters_.expert_hits += (uint64_t) n;
        }
    }

    // After a step (direct uploads): the decode steps' routing comes back from the device; the step's most used
    // experts that are not resident move into VRAM - into a free slot, or in place of the resident expert with the
    // lowest score when theirs is higher - at most `budget` a step. The DMA copies and the table update queue on the
    // compute stream before the next step's products.
    void manage(int64_t T_dev) {
        if (fakehit_) {
            return;
        }
        const int64_t NE = hp_.n_expert, NU = hp_.n_expert_used;
        static const bool hdbg = std::getenv("NC_HS_DEBUG") != nullptr;
        const double ms0 = hdbg ? hs_ms() : 0.0;
        hs_note(6, (int) T_dev, 0, 0);
        wsync(6);
        if (hdbg && hs_ms() - ms0 > 20.0) {
            std::fprintf(stderr, "[hs] %.1f manage sync took %.1f ms (late %u)\n", hs_ms(), hs_ms() - ms0,
                         hs_late_h_ ? *hs_late_h_ : 0u);
        }
        hs_wait();
        hs_step_ = false;
        if (T_dev > 0) {
            static FILE * rlog = std::getenv("NC_ROUTE_LOG") ? std::fopen(std::getenv("NC_ROUTE_LOG"), "w") : nullptr;
            for (uint32_t il = 0; rlog && il < hp_.n_all(); ++il) {
                if (hp_.is_moe(il) && sel_n_[il] > 0) {
                    const int32_t * sl = h_.selring + (size_t) il * 8 * NU;
                    std::fprintf(rlog, "%llu %u %d", (unsigned long long) step_, il, sel_n_[il]);
                    for (int64_t i = 0; i < (int64_t) sel_n_[il] * NU; ++i) std::fprintf(rlog, " %d", sl[i]);
                    std::fprintf(rlog, "\n");
                }
            }
            if (xpf_stats_) {
                // the prediction's recall: of the step's selected (layer, expert) pairs, the ones predicted
                for (uint32_t il = 0; il < hp_.n_layer; ++il) {
                    if (!hp_.is_moe(il) || sel_n_[il] <= 0 || il == first_moe()) continue;
                    const int32_t * sl = h_.selring + (size_t) il * 8 * NU;
                    const int32_t * pr = h_xpf_ + (size_t) il * 8 * NU;
                    const int64_t P = (int64_t) sel_n_[il] * NU;
                    for (int64_t i = 0; i < P; ++i) {
                        bool f = false;
                        for (int64_t j = 0; j < P && !f; ++j) f = pr[j] == sl[i];
                        xpf_hit_ += f;
                        xpf_tot_++;
                        if (slot_of_[(size_t) il * NE + sl[i]] < 0) {
                            xpf_mtot_++;
                            xpf_mhit_ += f;
                        }
                    }
                }
            }
            for (uint32_t il = 0; il < hp_.n_all(); ++il) {
                if (hp_.is_moe(il) && sel_n_[il] > 0) {
                    const int32_t * sl = h_.selring + (size_t) il * 8 * NU;
                    for (int64_t i = 0; i < (int64_t) sel_n_[il] * NU; ++i) {
                        note_use(il, sl[i], 1);
                    }
                }
            }
            // Account for MTP layer draft accesses (run at T=1 between verify rounds, where misses are unhidden).
            if (mtp_on_ && !mtp_draft_sel_.empty() && hp_.is_moe(hp_.n_layer)) {
                const float dw = std::max(1.0f, mtp_boost_);
                const size_t base = (size_t) hp_.n_layer * NE;
                for (int32_t e : mtp_draft_sel_) {
                    const size_t key = base + (size_t) e;
                    score_[key] += dw;
                    used_step_[key] = step_;
                }
                mtp_draft_sel_.clear();
            }
        }
        std::fill(sel_n_.begin(), sel_n_.end(), 0);
        const float dec = T_dev > 0 ? decay_ : 0.995f;
        for (float & v : score_) {
            v *= dec;
        }
        revive();
        // Move experts asynchronously on cs_ whenever available (decode AND post-prefill so prefill never stalls
        // waiting on synchronous H2D expert cache population; pf_start/empty_lent resolve pend_ before reusing cs_).
        const bool bg = cs_ != nullptr && !std::getenv("NC_NO_BG");
        int n_upd = 0, moved = 0;
        auto set_entry = [&](size_t key, const uint8_t * up, const uint8_t * dn) {
            const uint32_t il = (uint32_t) (key / NE);
            const int64_t e = (int64_t) (key % NE);
            const size_t i0 = (size_t) il * 2 * NE + e;
            htab_[i0] = up;
            htab_[i0 + NE] = dn;
            h_.upd_idx[n_upd] = (int32_t) i0;
            h_.upd_val[n_upd++] = up;
            h_.upd_idx[n_upd] = (int32_t) (i0 + NE);
            h_.upd_val[n_upd++] = dn;
        };
        // the stager's landing pads: the experts it copied into them this step are resident now; then the pads are
        // filled up again with the lowest-scoring resident experts (out of the table before the next step)
        const bool pads = hs_on_ && hs_land_ > 0;
        if (pads) {
            for (const auto & [sl, key] : hs_landed_) {
                slot_of_[(size_t) key] = sl;
                slot_key_[(size_t) sl] = key;
                uint8_t * dst = slot_ptr(sl);
                set_entry((size_t) key, dst, dst + max_up_bytes_);
                ++uploads_;
            }
            hs_landed_.clear();
            hs_pads_.erase(hs_pads_.begin(), hs_pads_.begin() + std::min<size_t>(hs_pad_i_, hs_pads_.size()));
            hs_pad_sc_.erase(hs_pad_sc_.begin(), hs_pad_sc_.begin() + std::min<size_t>(hs_pad_i_, hs_pad_sc_.size()));
            hs_pad_i_ = 0;
            if (T_dev > 0 && (int) hs_pads_.size() < hs_land_) {
                std::vector<std::pair<float, int32_t>> vic;
                vic.reserve((size_t) n_slots_);
                for (int64_t i = 0; i < n_slots_; ++i) {
                    const int64_t k2 = slot_key_[(size_t) i];
                    if (k2 >= 0 && slot_of_[(size_t) k2] == (int32_t) i && used_step_[(size_t) k2] != step_ &&
                        !pend_key_[(size_t) k2]) {
                        vic.push_back({score_[(size_t) k2], (int32_t) i});
                    }
                }
                const size_t nv = std::min(vic.size(), (size_t) hs_land_ - hs_pads_.size());
                std::partial_sort(vic.begin(), vic.begin() + nv, vic.end(),
                                  [](const auto & a, const auto & b) { return a.first < b.first; });
                for (size_t v = 0; v < nv; ++v) {
                    const int32_t sl = vic[v].second;
                    const int64_t old = slot_key_[(size_t) sl];
                    slot_of_[(size_t) old] = -1;
                    set_entry((size_t) old, host_rows((uint32_t) (old / NE), (int32_t) (old % NE), true),
                              host_rows((uint32_t) (old / NE), (int32_t) (old % NE), false));
                    slot_key_[(size_t) sl] = -1;
                    hs_pads_.push_back(sl);
                    hs_pad_sc_.push_back(vic[v].first);
                }
            }
            for (float & v : hs_pad_sc_) {
                v *= dec;
            }
            // the pads in their evicted residents' score order: the cheapest first
            std::vector<size_t> ord(hs_pads_.size());
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return hs_pad_sc_[a] < hs_pad_sc_[b]; });
            std::vector<int32_t> p2;
            std::vector<float> s2;
            for (size_t i : ord) {
                p2.push_back(hs_pads_[i]);
                s2.push_back(hs_pad_sc_[i]);
            }
            hs_pads_.swap(p2);
            hs_pad_sc_.swap(s2);
        }
        if (!bg) {
            pend_resolve();
        } else if (!pend_.empty()) {
            if (!kg::event_done(pend_ev_)) {
                if (n_upd > 0) {  // (the pads' table entries)
                    upd_final(n_upd);
                    ops_->copy(L_, b_.upd_idx, h_.upd_idx, 4ull * n_upd);
                    ops_->copy(L_, b_.upd_val, h_.upd_val, 8ull * n_upd);
                    kg::table_set(st_, b_.etab, b_.upd_idx, b_.upd_val, n_upd);
                }
                return;  // the last moves are still on the bus: none new this step
            }
            for (const auto & [sl, key] : pend_) {
                slot_of_[(size_t) key] = sl;
                pend_key_[(size_t) key] = 0;
                uint8_t * dst = slot_ptr(sl);
                set_entry((size_t) key, dst, dst + max_up_bytes_);
            }
            pend_.clear();
        }
        const int budget = T_dev > 0 ? (pads ? std::min(adapt_, 4) : adapt_) : adapt_pp_;
        const bool has_free = !free_slots_.empty();
        // When free VRAM slots just revived (e.g. prompt arena after prefill), backfill the highest-scoring warm
        // experts immediately instead of waiting dozens of tokens for each to miss individually.
        std::vector<int64_t> cand;
        cand.reserve(has_free ? 1024 : 256);
        for (size_t k = 0; k < used_step_.size(); ++k) {
            if (slot_of_[k] < 0 && !pend_key_[k] && (used_step_[k] == step_ || (has_free && score_[k] > 0.0f))) {
                if (pads && T_dev > 0 && !has_free && (int64_t) (k / NE) < (int64_t) hp_.n_layer) {
                    continue;  // the trunk's misses land in the stager's pads
                }
                cand.push_back((int64_t) k);
            }
        }
        // (free slots - the arena's after a prompt: NC_FILL experts a decode step move in, default 512)
        static const int fill_dec = std::getenv("NC_FILL") ? std::max(1, std::atoi(std::getenv("NC_FILL"))) : 512;
        const int max_free_move = bg ? (T_dev > 0 ? fill_dec : 512) : (int) free_slots_.size();
        const size_t need_c = std::min(cand.size(), (size_t) (budget + max_free_move));
        if (need_c < cand.size()) {
            std::partial_sort(cand.begin(), cand.begin() + need_c, cand.end(),
                              [&](int64_t a, int64_t b) { return score_[a] > score_[b]; });
            cand.resize(need_c);
        } else {
            std::sort(cand.begin(), cand.end(), [&](int64_t a, int64_t b) { return score_[a] > score_[b]; });
        }
        // Single-pass victim list (O(S) instead of O(budget * S)) when evictions may be needed.
        std::vector<std::pair<float, int32_t>> victims;
        size_t vic_i = 0;
        if (cand.size() > free_slots_.size() && budget > 0) {
            victims.reserve((size_t) slots_total());
            for (int64_t i = 0; i < slots_total(); ++i) {
                const int64_t k2 = slot_key_[(size_t) i];
                if (k2 >= 0 && slot_of_[(size_t) k2] == (int32_t) i && used_step_[(size_t) k2] != step_) {
                    victims.push_back({score_[(size_t) k2], (int32_t) i});
                }
            }
            const size_t kv = std::min(victims.size(), (size_t) budget);
            std::partial_sort(victims.begin(), victims.begin() + kv, victims.end(),
                              [](const auto & a, const auto & b) { return a.first < b.first; });
            victims.resize(kv);
        }
        std::vector<std::pair<int32_t, int64_t>> copies;
        int free_moved = 0;
        for (int64_t key : cand) {
            if (n_upd + 4 > k_upd_cap) {
                break;
            }
            int32_t sl = -1;
            if (!free_slots_.empty()) {
                if (free_moved >= max_free_move) {
                    break;
                }
                sl = free_slots_.back();
                free_slots_.pop_back();
                ++free_moved;
            } else {
                if (moved >= budget || vic_i >= victims.size()) {
                    break;
                }
                const float best = victims[vic_i].first;
                if (score_[(size_t) key] <= best + margin_) {
                    break;  // the rest score lower still
                }
                sl = victims[vic_i++].second;
                const int64_t old = slot_key_[(size_t) sl];
                slot_of_[(size_t) old] = -1;
                set_entry((size_t) old, host_rows((uint32_t) (old / NE), (int32_t) (old % NE), true),
                          host_rows((uint32_t) (old / NE), (int32_t) (old % NE), false));
                ++moved;
            }
            const uint32_t il = (uint32_t) (key / NE);
            const int32_t e = (int32_t) (key % NE);
            const dlayer & d = dl_[il];
            uint8_t * dst = slot_ptr(sl);
            slot_key_[(size_t) sl] = key;
            if (bg) {
                copies.push_back({sl, key});
                pend_.push_back({sl, key});
                pend_key_[(size_t) key] = 1;
            } else {
                kg::copy_h2d(st_, dst, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
                kg::copy_h2d(st_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * down_bytes(il),
                             down_bytes(il));
                slot_of_[(size_t) key] = sl;
                set_entry((size_t) key, dst, dst + max_up_bytes_);
            }
            ++uploads_;
        }
        if (bg && !copies.empty()) {
            // the evicted experts' entries go back to the host's rows first (on the compute stream); the copy stream
            // overwrites their slots only after that
            if (n_upd > 0) {
                upd_final(n_upd);
                ops_->copy(L_, b_.upd_idx, h_.upd_idx, 4ull * n_upd);
                ops_->copy(L_, b_.upd_val, h_.upd_val, 8ull * n_upd);
                kg::table_set(st_, b_.etab, b_.upd_idx, b_.upd_val, n_upd);
                n_upd = 0;
            }
            kg::event_record(st_, tbl_ev_);
            kg::stream_wait(cs_, tbl_ev_);
            for (const auto & [sl, key] : copies) {
                const uint32_t il = (uint32_t) (key / NE);
                const int32_t e = (int32_t) (key % NE);
                const dlayer & d = dl_[il];
                uint8_t * dst = slot_ptr(sl);
                kg::copy_h2d(cs_, dst, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
                kg::copy_h2d(cs_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * down_bytes(il),
                             down_bytes(il));
            }
            kg::event_record(cs_, pend_ev_);
        }
        if (n_upd > 0) {
            upd_final(n_upd);
            ops_->copy(L_, b_.upd_idx, h_.upd_idx, 4ull * n_upd);
            ops_->copy(L_, b_.upd_val, h_.upd_val, 8ull * n_upd);
            kg::table_set(st_, b_.etab, b_.upd_idx, b_.upd_val, n_upd);
        }
    }

    // ---- buffers

    // The buffers whose size follows a step's inputs: a set for decode steps (permanent, the graphs' addresses) and
    // one for prompt steps (in the prompt arena: expert slots while no prompt runs). `al` allocates; nullptr: dalloc.
    template <class A> void alloc_act(dbufs & b, int64_t T, A al) {
        const int64_t E = hp_.n_embd, C = hp_.ssm_channels();
        const int64_t h = hp_.ssm_heads, v = hp_.ssm_v(), r = hp_.ssm_r;
        const int64_t H = hp_.n_head, D = hp_.head_dim;
        const int64_t NU = hp_.n_expert_used, LD = hp_.n_latent;
        int64_t F = 0, FX = 0;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            F = std::max<int64_t>(F, hp_.n_ff[il]);
            FX = std::max<int64_t>(FX, hp_.n_ff_exp[il]);
        }
        auto fl = [&](int64_t n) { return (float *) al(4ull * (uint64_t) n); };
        b.S = fl(T * hp_.hc * E);
        b.cur = fl(T * E);
        b.shortcut = fl(T * E);
        b.y = fl(T * E);
        b.tmp = fl(T * E);
        b.emb = fl(T * E);
        b.qkv = fl(T * C);
        b.mixed = fl(T * C);
        b.beta = fl(T * h * r);
        b.alpha = fl(T * h);
        b.gate = fl(T * h * v);
        b.gout = fl(T * h * v);
        b.q = fl(T * H * D);
        b.aout = fl(T * H * D);
        b.iq = fl(T * hp_.idx_n_head * hp_.idx_dim);
        b.kt = fl(T * D);
        b.vt = fl(T * D);
        b.ikt = fl(T * hp_.idx_dim);
        b.iw = fl(T * hp_.idx_n_head);
        b.xn = fl(T * E);
        b.ffu = fl(T * std::max(F, FX));
        b.rlog = fl(T * hp_.n_expert);
        b.lat = fl(T * LD);
        b.routed = fl(T * LD);
        b.gath = fl(T * NU * LD);
        b.eu_rows = (int32_t) std::min<int64_t>(T * NU, std::max<int64_t>(4096, T));
        b.eu = fl(std::max<int64_t>(b.eu_rows, 8 * NU) * FX);
        b.eo = fl(T * NU * LD);
        b.rows = (int32_t *) al(4ull * T * NU);
        b.pos = (int32_t *) al(4ull * T * NU);
        b.wts = fl(T * NU);
        if (m_.has_mtp()) {
            b.hm = fl((T + 1) * E);  // the MTP block's h rows (one more: the pair before the step's first input)
            b.mres = fl(T * E);      // its residual
        }
        b.psel = (int32_t *) al(4ull * T * NU);
        b.pwts = fl(T * NU);
        // the attention's scores: a decode step needs one row a head over the context; a prompt step's blocks
        b.sc_n = std::max<int64_t>(T > 64 ? k_score_floats : 0, H * o_.n_ctx);
        // (a decode step's inputs score in one launch: a row each)
        b.isc_n = std::max<int64_t>(T > 64 ? k_isc_floats : 0, o_.n_ctx * std::min<int64_t>(T, 16));
        b.sc = fl(b.sc_n);
        b.isc = fl(b.isc_n);
        b.keep = (uint8_t *) al((uint64_t) b.isc_n);
        if (hp_.idx_top_k > 0) {
            b.kidx_t = std::min<int64_t>(T, 16);
            b.kidx = (int32_t *) al(4ull * (uint64_t) b.kidx_t * hp_.idx_top_k);
            b.kcnt = (int32_t *) al(4ull * (uint64_t) b.kidx_t);
            if (T > 64) {
                b.pcnt = (int32_t *) al(4ull * (uint64_t) T);
            }
        }
        b.tiles_stride = 3 * (T * NU + hp_.n_expert);
        b.tiles = (int32_t *) al(4ull * (uint64_t) b.tiles_stride * hp_.n_all());
        if (T > 64) {
            b.xq8_bytes = (uint64_t) T * (uint64_t) (E + E / 32 * 4) + 256ull;
            b.xq8 = (uint8_t *) al(b.xq8_bytes);
        } else {
            b.xq8 = nullptr;
            b.xq8_bytes = 0;
        }
    }
    uint64_t act_bytes(int64_t T) {
        uint64_t n = 0;
        dbufs tmp = b_;
        alloc_act(tmp, T, [&](uint64_t bytes) -> void * {
            n += (bytes + 255) & ~(uint64_t) 255;
            return nullptr;
        });
        return n;
    }

    void alloc_buffers() {
        k_chunk = std::getenv("NC_CHUNK") ? std::max(1, std::atoi(std::getenv("NC_CHUNK"))) : k_chunk_def;
        const int64_t T = k_chunk, E = hp_.n_embd;
        const int64_t NU = hp_.n_expert_used;
        int64_t FX = 0;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            FX = std::max<int64_t>(FX, hp_.n_ff_exp[il]);
        }
        // the buffers every step shares
        b_.pvpart = dfloats(k_pv_part);
        {
            std::vector<int32_t> id((size_t) (T * NU));
            std::iota(id.begin(), id.end(), 0);
            b_.ident = (int32_t *) dalloc(4 * T * NU);
            ops_->copy(L_, b_.ident, id.data(), 4 * id.size());
        }
        b_.etab = (const uint8_t **) dalloc(8ull * 2 * hp_.n_all() * hp_.n_expert);
        b_.ptab = (const uint8_t **) dalloc(8ull * 2 * hp_.n_all() * hp_.n_expert);
        h_.etab = (const uint8_t **) dalloc(8ull * 2 * hp_.n_all() * hp_.n_expert, q4_mem::host_mapped);
        h_.tiles = (int32_t *) dalloc(4ull * 3 * (T * NU + hp_.n_expert) * hp_.n_all(), q4_mem::host_mapped);
        grouped_ = !std::getenv("NC_GROUPED") || std::atoi(std::getenv("NC_GROUPED")) != 0;
        b_.dsel = (int32_t *) dalloc(4 * 8 * NU);
        b_.dpos = (int32_t *) dalloc(64);
        b_.x8 = dalloc(kg::x8_scratch_bytes());
        x8n_ = dalloc(kg::x8n_scratch_bytes());
        h_.pos = (int32_t *) dalloc(64, q4_mem::host_pinned);
        graphs_ = !std::getenv("NC_GRAPHS") || std::atoi(std::getenv("NC_GRAPHS")) != 0;
        prec_ = std::getenv("NC_PREC") ? std::atoi(std::getenv("NC_PREC")) : 1;
        fast_down_ = !std::getenv("NC_FASTDOWN") || std::atoi(std::getenv("NC_FASTDOWN")) != 0;
        b_.codes = dfloats(8 * NU * kg::moe_codes_floats((int) FX, 2));
        b_.dwts = dfloats(8 * NU);
        h_.selring = (int32_t *) dalloc(4ull * hp_.n_all() * 8 * NU, q4_mem::host_pinned);
        sel_n_.assign(hp_.n_all(), 0);
        h_.upd_idx = (int32_t *) dalloc(4ull * k_upd_cap, q4_mem::host_pinned);
        h_.upd_val = (const uint8_t **) dalloc(8ull * k_upd_cap, q4_mem::host_pinned);
        b_.upd_idx = (int32_t *) dalloc(4ull * k_upd_cap);
        b_.upd_val = (const uint8_t **) dalloc(8ull * k_upd_cap);
        b_.logits = dfloats(k_head_rows * hp_.n_vocab);
        h_.emb = (float *) dalloc(4 * T * E, q4_mem::host_mapped);
        h_.rlog = (float *) dalloc(4 * T * hp_.n_expert, q4_mem::host_pinned);
        h_.psel = (int32_t *) dalloc(4 * T * NU, q4_mem::host_mapped);
        h_.pwts = (float *) dalloc(4 * T * NU, q4_mem::host_mapped);
        host_route_ = std::getenv("NC_HOSTROUTE") && std::atoi(std::getenv("NC_HOSTROUTE")) != 0;
        idx_stride_ = 3 * T * NU;
        h_.idx = (int32_t *) dalloc(4ull * 2 * idx_stride_, q4_mem::host_mapped);
        h_.logits = (float *) dalloc(4ull * k_head_rows * hp_.n_vocab, q4_mem::host_pinned);
        try {
            hd_emb_   = kg::host_device_ptr(h_.emb);
            hd_psel_  = const_cast<uint8_t *>(kg::host_device_ptr(h_.psel));
            hd_pwts_  = const_cast<uint8_t *>(kg::host_device_ptr(h_.pwts));
            hd_idx_   = kg::host_device_ptr(h_.idx);
            hd_etab_  = kg::host_device_ptr(h_.etab);
            hd_tiles_ = kg::host_device_ptr(h_.tiles);
        } catch (...) {
            hd_emb_ = hd_idx_ = hd_etab_ = hd_tiles_ = nullptr;
            hd_psel_ = hd_pwts_ = nullptr;
        }
        // the decode steps' own (and, without an arena, every step's)
        small_T_ = std::max<int64_t>(1, dev_route_max_);
        b_small_ = b_;
        alloc_act(b_small_, small_T_, [&](uint64_t n) { return dalloc(n); });
        b_ = b_small_;
        ops_->sync(L_);
    }
    // The decode steps' stage for missed experts (NC_STAGE slots; unique misses are compacted into 0..stage_n_-1).
    void alloc_stage() {
        const int def_n = o_.spec_window > 0 ? std::min<int>(20, std::max<int>(1, o_.spec_window) * (int) hp_.n_expert_used) : 40;
        const int n = std::getenv("NC_STAGE") ? std::atoi(std::getenv("NC_STAGE")) : def_n;
        if (!direct_ || n <= 0) {
            return;
        }
        hrange_.assign(hp_.n_all(), {nullptr, nullptr});
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            const gguf_tensor * t = dl_[il].up_exps;
            if (t && hdev_.count(t)) {
                const uint8_t * a = hdev_.at(t);
                hrange_[il] = {a, a + (uint64_t) hp_.n_expert * up_bytes(il)};
            }
        }
        stage_n_ = std::min<int>(n, (int) (small_T_ * hp_.n_expert_used));
        stage_ = (uint8_t *) dalloc((uint64_t) stage_n_ * slot_bytes_);
        stage_tab_ = (const uint8_t **) dalloc(8ull * 2 * hp_.n_expert);
        // the cross-layer expert prefetch (NC_XPF=1): at a MoE layer's start the next MoE layer's routing
        // is predicted from the current streams and its missed experts are staged ahead into one of two buffers
        // (off by default: the stage copies are shader reads of the bus, which slow the products they overlap)
        xpf_on_ = std::getenv("NC_XPF") && std::atoi(std::getenv("NC_XPF")) != 0;
        const bool hs_req = std::getenv("NC_HSTAGE") && std::atoi(std::getenv("NC_HSTAGE")) != 0;
        if (xpf_on_ || hs_req) {
            const int64_t NE = hp_.n_expert, NU = hp_.n_expert_used;
            xpf_n_ = std::getenv("NC_XPF_N") ? std::max(1, std::atoi(std::getenv("NC_XPF_N"))) : stage_n_;
            for (int k = 0; k < 2; ++k) {
                xpf_stage_[k] = (uint8_t *) dalloc((uint64_t) xpf_n_ * slot_bytes_);
                xpf_tab_[k] = (const uint8_t **) dalloc(8ull * 2 * NE);
                xpf_sel_[k] = (int32_t *) dalloc(4ull * 8 * NU);
            }
            xpf_x_[0] = dfloats(8 * hp_.n_embd);
            xpf_x_[1] = dfloats(8 * hp_.n_embd);
            xpf_rlog_ = dfloats(8 * NE);
            xpf_wts_ = dfloats(8 * NU);
            xpf_stats_ = std::getenv("NC_XPF_STATS") != nullptr;
            if (xpf_stats_) {
                h_xpf_ = (int32_t *) dalloc(4ull * hp_.n_all() * 8 * NU, q4_mem::host_mapped);
                hd_xpf_ = const_cast<uint8_t *>(kg::host_device_ptr(h_xpf_));
            }
            hs_alloc();
            next_moe_.assign(hp_.n_layer, -1);
            int nx = -1;
            for (int il = (int) hp_.n_layer - 1; il >= 0; --il) {
                next_moe_[(size_t) il] = nx;
                if (hp_.is_moe((uint32_t) il)) {
                    nx = il;
                }
            }
        }
    }

    // A verify window (append(..., verify_window), window_keep): per recurrent layer the states after each input
    // but the last, the conv window before and the inputs; the MTP block's h rows. NC_VERIFY_WINDOW=n (0: none)
    void alloc_window() {
        const int def_w = o_.spec_window > 0 ? (o_.spec_window <= 1 ? 0 : std::min<int>(4, o_.spec_window)) : 4;
        const int W = std::getenv("NC_VERIFY_WINDOW") ? std::atoi(std::getenv("NC_VERIFY_WINDOW")) : def_w;
        info_.verify_window = W >= 2 ? std::min<int>(W, (int) small_T_) : 0;
        if (info_.verify_window == 0) {
            return;
        }
        const int64_t Wn = info_.verify_window, h = hp_.ssm_heads, dd = hp_.ssm_state, v = hp_.ssm_v();
        win_s_.assign(hp_.n_layer, nullptr);
        win_conv_.assign(hp_.n_layer, nullptr);
        win_x_.assign(hp_.n_layer, nullptr);
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            if (hp_.is_recr(il)) {
                win_s_[il] = dfloats((Wn - 1) * h * dd * v);
                win_conv_[il] = dfloats((int64_t) hp_.conv_state_floats());
                win_x_[il] = dfloats(Wn * hp_.ssm_channels());
            }
        }
        win_h_ = dfloats(Wn * hp_.n_embd);
    }

    // The prompt arena: the stream ring, then the prompt steps' buffers - while no prompt step runs, expert slots
    void alloc_arena() {
        const uint64_t ring = (uint64_t) stream_n_ * slot_bytes_;
        const uint64_t act = act_bytes(k_chunk);
        arena_bytes_ = ((ring + act + slot_bytes_ - 1) / slot_bytes_) * slot_bytes_;
        arena_ = (uint8_t *) dalloc(arena_bytes_);
        stream_ = arena_;
        stream_up_ = arena_;
        stream_dn_ = arena_ + (uint64_t) stream_n_ * max_up_bytes_;
        uint64_t off = ring;
        b_big_ = b_;
        alloc_act(b_big_, k_chunk, [&](uint64_t n) -> void * {
            void * p = arena_ + off;
            off += (n + 255) & ~(uint64_t) 255;
            return p;
        });
        arena_busy_ = true;  // (until the first decode step: plan_lending hands its slots out)
    }

    // ---- the expert cache

    void alloc_slots(int64_t n) {
        // the last n_expert slots are the prompt steps' stream area (direct uploads): a step's experts that are not
        // resident are copied there for the step, and nothing resident is evicted for them
        slots_ = (uint8_t *) dalloc((uint64_t) n * slot_bytes_);
        n_slots_ = n;
        slot_key_.assign((size_t) n, -1);
        slot_tick_.assign((size_t) n, 0);
        slot_of_.assign((size_t) hp_.n_all() * hp_.n_expert, -1);
        for (int64_t i = n - 1; i >= 0; --i) {
            free_slots_.push_back((int32_t) i);
        }
        ring_n_ = (int) std::max<uint64_t>(1, staging_bytes_ / slot_bytes_);
    }

    // the slot of (il, e), uploading it when it is not resident; `tick` marks the slots of the running layer
    int32_t expert_slot(uint32_t il, int32_t e, uint64_t tick, int & ring_used) {
        const size_t key = (size_t) il * hp_.n_expert + e;
        ++counters_.expert_lookups;
        int32_t s = slot_of_[key];
        if (s >= 0) {
            ++counters_.expert_hits;
            slot_tick_[(size_t) s] = tick;
            return s;
        }
        if (!free_slots_.empty()) {
            s = free_slots_.back();
            free_slots_.pop_back();
        } else {
            // least recently used, never one of this layer's
            uint64_t best = UINT64_MAX;
            for (int64_t i = 0; i < n_slots_; ++i) {
                if (slot_tick_[(size_t) i] < best) {
                    best = slot_tick_[(size_t) i];
                    s = (int32_t) i;
                }
            }
            if (best >= tick) {
                throw error("nemochonk gpu backend: the expert cache cannot hold one layer's experts");
            }
            slot_of_[(size_t) slot_key_[(size_t) s]] = -1;
        }
        slot_key_[(size_t) s] = (int64_t) key;
        slot_tick_[(size_t) s] = tick;
        slot_of_[key] = s;
        const dlayer & d = dl_[il];
        const uint64_t ub = q4::row_bytes(d.up_exps->type, d.up_exps->ne[0]) * (uint64_t) d.up_exps->ne[1];
        const uint64_t db = q4::row_bytes(d.down_exps->type, d.down_exps->ne[0]) * (uint64_t) d.down_exps->ne[1];
        ++uploads_;
        if (direct_) {
            uint8_t * dst = slots_ + (uint64_t) s * slot_bytes_;
            kg::copy_h2d(st_, dst, d.up_exps->data + (uint64_t) e * ub, ub);
            kg::copy_h2d(st_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * db, db);
            return s;
        }
        // through the staging ring: wait for the copies queued from it before refilling it
        if (ring_used == ring_n_) {
            ops_->sync(L_);
            ring_used = 0;
        }
        uint8_t * stg = staging_ + (uint64_t) ring_used * slot_bytes_;
        std::memcpy(stg, d.up_exps->data + (uint64_t) e * ub, ub);
        std::memcpy(stg + max_up_bytes_, d.down_exps->data + (uint64_t) e * db, db);
        ops_->copy(L_, slots_ + (uint64_t) s * slot_bytes_, stg, max_up_bytes_ + db);
        ++ring_used;
        return s;
    }

    // ---- sequences

    dev_recr new_recr(q4_mem kind = q4_mem::device) {
        dev_recr r;
        r.conv = (float *) ops_->alloc(0, 4 * hp_.conv_state_floats(), kind);
        r.s = (float *) ops_->alloc(0, 4 * hp_.ssm_state_floats(), kind);
        return r;
    }
    void copy_recr(const dev_recr & a, dev_recr & b) {
        ops_->copy(L_, b.conv, a.conv, 4 * hp_.conv_state_floats());
        ops_->copy(L_, b.s, a.s, 4 * hp_.ssm_state_floats());
    }
    void free_recr(std::vector<dev_recr> & v, q4_mem kind = q4_mem::device) {
        for (auto & r : v) {
            if (r.conv) {
                ops_->release(0, r.conv, kind);
                ops_->release(0, r.s, kind);
            }
        }
        v.clear();
    }
    void free_seq(dev_seq & s) {
        free_recr(s.recr);
        if (s.mtp_h) {
            ops_->release(0, s.mtp_h, q4_mem::device);
            s.mtp_h = nullptr;
        }
        if (s.kvset >= 0) {
            kv_owner_[(size_t) s.kvset] = -1;  // (its buffers stay: the set goes back to the pool)
            s.kvset = -1;
        }
        s.attn.clear();
    }

    // ---- the K/V sets and the experts lent their unused tails
    //
    // Each sequence's K, V and indexer keys are made at the start (n_seq_max sets of n_ctx positions). Until a
    // sequence's length reaches it, the end of each of those arrays holds expert slots like the pool's: slot j of an
    // array (from its end) stays valid while its set's sequence is at most lent_limit_ long. reclaim() empties the
    // ones a step is about to write (their experts read from the host again), revive() hands them back when the
    // sequence is shorter again by a margin.
    void alloc_kv_sets() {
        kv_sets_.assign((size_t) o_.n_seq_max, {});
        kv_owner_.assign((size_t) o_.n_seq_max, -1);
        for (auto & set : kv_sets_) {
            set.assign(hp_.n_all(), {});
            for (uint32_t il = 0; il < hp_.n_all(); ++il) {
                if (hp_.is_recr(il)) {
                    continue;
                }
                dev_attn & a = set[il];
                a.k = (int8_t *) dalloc((uint64_t) o_.n_ctx * hp_.head_dim);
                a.v = (int8_t *) dalloc((uint64_t) o_.n_ctx * hp_.head_dim);
                a.ik = (int8_t *) dalloc((uint64_t) o_.n_ctx * hp_.idx_dim);
                a.ks = dfloats(o_.n_ctx);
                a.vs = dfloats(o_.n_ctx);
                a.iks = dfloats(o_.n_ctx);
            }
        }
    }
    void plan_lending() {
        lent_ptr_.clear();
        lent_limit_.clear();
        lent_set_.clear();
        if (!direct_ || fakehit_) {
            return;
        }
        if (std::getenv("NC_NO_LEND")) {
            goto arena;
        }
        for (size_t q = 0; q < kv_sets_.size(); ++q) {
            for (uint32_t il = 0; il < hp_.n_all(); ++il) {
                if (hp_.is_recr(il)) {
                    continue;
                }
                const dev_attn & a = kv_sets_[q][il];
                const std::pair<uint8_t *, int64_t> arrays[3] = {{(uint8_t *) a.k, (int64_t) hp_.head_dim},
                                                                 {(uint8_t *) a.v, (int64_t) hp_.head_dim},
                                                                 {(uint8_t *) a.ik, (int64_t) hp_.idx_dim}};
                for (const auto & ar : arrays) {
                    const uint64_t len = (uint64_t) o_.n_ctx * ar.second;
                    for (uint64_t j = 1; j * slot_bytes_ + 256 <= len; ++j) {
                        const uint64_t off = (len - j * slot_bytes_) & ~(uint64_t) 255;
                        const int64_t limit = (int64_t) (off / (uint64_t) ar.second);
                        if (limit < k_lend_margin) {
                            break;
                        }
                        lent_ptr_.push_back(ar.first + off);
                        lent_limit_.push_back(limit);
                        lent_set_.push_back((int) q);
                    }
                }
            }
        }
    arena:
        // the prompt arena's slots (set -1): free while no prompt step runs
        n_arena_ = (int64_t) (arena_bytes_ / slot_bytes_);
        for (int64_t j = 0; j < n_arena_; ++j) {
            lent_ptr_.push_back(arena_ + (uint64_t) j * slot_bytes_);
            lent_limit_.push_back(INT64_MAX);
            lent_set_.push_back(-1);
        }
        arena_busy_ = false;
        // the slots past the pool: free (dead = false) while their sets are empty
        const size_t n_lent = lent_ptr_.size();
        lent_dead_.assign(n_lent, 0);
        slot_key_.resize((size_t) n_slots_ + n_lent, -1);
        slot_tick_.resize((size_t) n_slots_ + n_lent, 0);
        // the lent slots with the most room are taken last (free_slots_ is a stack): the pool's first
        std::vector<size_t> ord(n_lent);
        std::iota(ord.begin(), ord.end(), 0);
        // (the arena's first: taken last of all - a prompt empties them)
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return lent_limit_[a] > lent_limit_[b]; });
        std::vector<int32_t> pool(free_slots_);
        free_slots_.clear();
        for (size_t i : ord) {
            free_slots_.push_back((int32_t) (n_slots_ + (int64_t) i));
        }
        free_slots_.insert(free_slots_.end(), pool.begin(), pool.end());
    }
    uint8_t * slot_ptr(int32_t sl) const {
        return sl < n_slots_ ? slots_ + (uint64_t) sl * slot_bytes_ : lent_ptr_[(size_t) (sl - n_slots_)];
    }
    int64_t slots_total() const { return n_slots_ + (int64_t) lent_ptr_.size(); }
    int64_t set_len(int q) const {
        const int32_t id = kv_owner_[(size_t) q];
        return id < 0 ? 0 : seqs_.at(id).n;
    }
    // Before a step writes positions below `need` in set q: its lent slots below that are emptied (their experts'
    // table entries back to the host's rows) and left dead.
    void reclaim(int q, int64_t need) {
        if (lent_ptr_.empty() || q < 0) {
            return;
        }
        empty_lent([&](size_t i) { return lent_set_[i] == q && lent_limit_[i] < need; });
    }
    // a prompt step: the arena becomes the ring and the step's buffers - as much of it as T inputs need (the rest
    // keeps its experts; a later, longer step of the prompt takes more, NC_ARENA_FULL=1: all of it at once)
    void arena_claim(int64_t T) {
        static const bool full = std::getenv("NC_ARENA_FULL") && std::atoi(std::getenv("NC_ARENA_FULL")) != 0;
        const int64_t Tn = full ? k_chunk : std::min<int64_t>(k_chunk, std::max<int64_t>(T, arena_T_));
        if (n_arena_ == 0) {
            arena_busy_ = true;
            return;
        }
        if (arena_busy_ && Tn <= arena_T_) {
            return;
        }
        const uint64_t need = (uint64_t) stream_n_ * slot_bytes_ + act_bytes(Tn);
        empty_lent([&](size_t i) { return lent_set_[i] < 0 && (uint64_t) (lent_ptr_[i] - arena_) < need; });
        uint64_t off = (uint64_t) stream_n_ * slot_bytes_;
        alloc_act(b_big_, Tn, [&](uint64_t n) -> void * {
            void * p = arena_ + off;
            off += (n + 255) & ~(uint64_t) 255;
            return p;
        });
        if (std::getenv("NC_ARENA_DEBUG")) {
            std::fprintf(stderr, "arena_claim T %lld Tn %lld need %llu off %llu arena %llu slot %llu xq8 %llu+%llu n_arena %lld\n",
                         (long long) T, (long long) Tn, (unsigned long long) need, (unsigned long long) off,
                         (unsigned long long) arena_bytes_, (unsigned long long) slot_bytes_,
                         (unsigned long long) (b_big_.xq8 ? (uint8_t *) b_big_.xq8 - arena_ : 0),
                         (unsigned long long) b_big_.xq8_bytes, (long long) n_arena_);
        }
        arena_T_ = Tn;
        arena_busy_ = true;
    }
    template <class P> void empty_lent(P pick) {
        bool hit = false;
        for (size_t i = 0; i < lent_ptr_.size() && !hit; ++i) {
            hit = !lent_dead_[i] && pick(i);
        }
        if (!hit) {
            return;
        }
        pend_resolve();  // (a background copy may still be writing a lent slot)
        const int64_t NE = hp_.n_expert;
        int n_upd = 0;
        bool any = false;
        for (size_t i = 0; i < lent_ptr_.size(); ++i) {
            if (lent_dead_[i] || !pick(i)) {
                continue;
            }
            any = true;
            lent_dead_[i] = 1;
            const int32_t sl = (int32_t) (n_slots_ + (int64_t) i);
            const int64_t key = slot_key_[(size_t) sl];
            if (key >= 0) {
                slot_of_[(size_t) key] = -1;
                slot_key_[(size_t) sl] = -1;
                const uint32_t il = (uint32_t) (key / NE);
                const int32_t e = (int32_t) (key % NE);
                const size_t i0 = (size_t) il * 2 * NE + e;
                htab_[i0] = host_rows(il, e, true);
                htab_[i0 + NE] = host_rows(il, e, false);
                h_.upd_idx[n_upd] = (int32_t) i0;
                h_.upd_val[n_upd++] = htab_[i0];
                h_.upd_idx[n_upd] = (int32_t) (i0 + NE);
                h_.upd_val[n_upd++] = htab_[i0 + NE];
                ++lent_reclaims_;
                if (n_upd + 2 > k_upd_cap) {
                    flush_upd(n_upd);
                    n_upd = 0;
                }
            }
        }
        if (any) {
            free_slots_.erase(std::remove_if(free_slots_.begin(), free_slots_.end(),
                                             [&](int32_t sl) { return sl >= n_slots_ && lent_dead_[(size_t) (sl - n_slots_)]; }),
                              free_slots_.end());
        }
        flush_upd(n_upd);
    }
    // NC_SLOT_CHECK=N (a debug check, every N-th step): every resident expert's slot against its host rows, the
    // device table against the host's (htab_) and that against the slots, and the lent slots in use against their
    // sets' lengths - a step's mismatches on stderr
    void dbg_slot_check(const dev_seq & s, int64_t T) {
        const int64_t NE = hp_.n_expert, ns = slots_total();
        static uint32_t * bad = nullptr;
        if (!bad) {
            bad = (uint32_t *) dalloc(4ull * 2 * (uint64_t) ns);
        }
        ops_->sync(L_);
        ops_->fill(L_, bad, 0, 4ull * 2 * (uint64_t) ns);
        int64_t checked = 0, logic = 0;
        for (int64_t sl = 0; sl < ns; ++sl) {
            const int64_t key = slot_key_[(size_t) sl];
            if (key < 0 || slot_of_[(size_t) key] != (int32_t) sl) {
                continue;
            }
            const uint32_t il = (uint32_t) (key / NE);
            const int32_t e = (int32_t) (key % NE);
            const uint8_t * dst = slot_ptr((int32_t) sl);
            kg::dbg_cmp(st_, dst, host_rows(il, e, true), up_bytes(il), bad + 2 * sl);
            kg::dbg_cmp(st_, dst + max_up_bytes_, host_rows(il, e, false), down_bytes(il), bad + 2 * sl + 1);
            ++checked;
            if (sl >= n_slots_) {
                const size_t i = (size_t) (sl - n_slots_);
                if (lent_dead_[i] || (lent_set_[i] >= 0 && lent_limit_[i] < s.n + T) ||
                    (lent_set_[i] < 0 && arena_busy_ && (uint64_t) (lent_ptr_[i] - arena_) <
                                                          (uint64_t) stream_n_ * slot_bytes_ + act_bytes(arena_T_))) {
                    ++logic;
                    std::fprintf(stderr, "[slot check] step %llu: lent slot %lld (set %d limit %lld dead %d) holds "
                                 "expert %u/%d, sequence %lld + %lld\n", (unsigned long long) step_, (long long) sl,
                                 lent_set_[i], (long long) lent_limit_[i], (int) lent_dead_[i], il, e, (long long) s.n,
                                 (long long) T);
                }
            }
        }
        std::vector<uint32_t> hb((size_t) 2 * ns);
        ops_->copy(L_, hb.data(), bad, 4ull * 2 * (uint64_t) ns);
        ops_->sync(L_);
        int64_t nbad = 0;
        for (int64_t sl = 0; sl < ns; ++sl) {
            if (hb[(size_t) 2 * sl] || hb[(size_t) 2 * sl + 1]) {
                const int64_t key = slot_key_[(size_t) sl];
                const bool lent = sl >= n_slots_;
                const size_t i = lent ? (size_t) (sl - n_slots_) : 0;
                if (++nbad <= 20) {
                    std::fprintf(stderr, "[slot check] step %llu: slot %lld (%s set %d limit %lld) expert %lld/%lld "
                                 "differs: up %u down %u\n", (unsigned long long) step_, (long long) sl,
                                 lent ? "lent" : "pool", lent ? lent_set_[i] : -2, lent ? (long long) lent_limit_[i] : -1LL,
                                 (long long) (key / NE), (long long) (key % NE), hb[(size_t) 2 * sl],
                                 hb[(size_t) 2 * sl + 1]);
                }
            }
        }
        // the device table against the host's
        const size_t nt = htab_.size();
        std::vector<const uint8_t *> dt(nt);
        ops_->copy(L_, dt.data(), b_.etab, 8ull * nt);
        ops_->sync(L_);
        int64_t tbad = 0;
        for (size_t i = 0; i < nt; ++i) {
            if (dt[i] != htab_[i] && ++tbad <= 10) {
                std::fprintf(stderr, "[slot check] step %llu: table entry %zu device %p host %p\n",
                             (unsigned long long) step_, i, (const void *) dt[i], (const void *) htab_[i]);
            }
        }
        // the host table against the slots
        int64_t hbad = 0;
        for (int64_t key = 0; key < (int64_t) slot_of_.size() && key < (int64_t) (nt / 2); ++key) {
            const uint32_t il = (uint32_t) (key / NE);
            const int32_t e = (int32_t) (key % NE);
            if (!hp_.is_moe(il) || !dl_[il].up_exps) {
                continue;
            }
            const size_t i0 = (size_t) il * 2 * NE + (size_t) e;
            const int32_t sl = slot_of_[(size_t) key];
            const uint8_t * want = sl >= 0 ? slot_ptr(sl) : host_rows(il, e, true);
            if (htab_[i0] != want && ++hbad <= 10) {
                std::fprintf(stderr, "[slot check] step %llu: expert %u/%d slot %d: host table %p, %p expected\n",
                             (unsigned long long) step_, il, e, sl, (const void *) htab_[i0], (const void *) want);
            }
        }
        std::fprintf(stderr, "[slot check] step %llu (seq %lld + %lld): %lld resident checked, %lld differ, %lld lent "
                     "misuse, %lld device table, %lld host table\n", (unsigned long long) step_, (long long) s.n,
                     (long long) T, (long long) checked, (long long) nbad, (long long) logic, (long long) tbad,
                     (long long) hbad);
    }
    // The table updates' values as the host's table holds them now: one batch may name an entry twice (an expert
    // copied in, then evicted again in the same manage() call) and k_table_set writes its entries in parallel, so
    // each one must carry the entry's final value (the host's table is always written in program order).
    void upd_final(int n_upd) {
        for (int i = 0; i < n_upd; ++i) {
            h_.upd_val[i] = htab_[(size_t) h_.upd_idx[i]];
        }
    }
    void flush_upd(int n_upd) {
        if (n_upd > 0) {
            upd_final(n_upd);
            ops_->copy(L_, b_.upd_idx, h_.upd_idx, 4ull * n_upd);
            ops_->copy(L_, b_.upd_val, h_.upd_val, 8ull * n_upd);
            kg::table_set(st_, b_.etab, b_.upd_idx, b_.upd_val, n_upd);
            ops_->sync(L_);  // (the pinned update rows are refilled by the next caller)
        }
    }
    // ---- the MTP head (Strata's run_mtp_batch and step_mtp_greedy, MIT, github.com/RubenTorney/Strata e3ecf5e0)
    //
    // MTP position i pairs the trunk's final-normed row of input i with the embedding of input i + 1; the block
    // attends over positions 0..i of its own cache (layer n_layer of the K/V sets). After each append the block runs
    // over the step's pairs (the first one with the h kept from the step before), so its cache follows the
    // sequence's; drafting runs it on from the last position, each draft's output row the next one's h.

    // the block over T pairs at positions i0..: emb rows and h rows in, the output rows (out_norm) over h
    void mtp_block(dev_seq & s, int64_t i0, int64_t T, const float * emb, float * h) {
        const int64_t E = hp_.n_embd;
        const uint32_t il = hp_.n_layer;
        const dsmall & sm = sm_[il];
        const float eps = hp_.rms_eps;
        kg::hc_read(st_, emb, (int) T, 1, (int) E, ones_, mtp_ne_, eps, b_.cur);
        kg::hc_read(st_, h, (int) T, 1, (int) E, ones_, mtp_nh_, eps, b_.xn);
        kg::concat_rows(st_, b_.cur, b_.xn, (int) T, (int) E, b_.S);
        mm(mtp_eh_, b_.S, 2 * E, T, b_.mres, E);
        kg::hc_read2(st_, b_.mres, (int) T, 1, (int) E, ones_, sm.pre_exp_norm, b_.shortcut, ones_, sm.attn_norm,
                     b_.cur, eps);
        const bool ov = can_overlap_moe(il, T);
        if (ov) {
            moe_stage_async(il, T);
        }
        mqa(il, s.attn[il], i0, T);
        kg::hc_write_read(st_, b_.mres, (int) T, 1, (int) E, ones_, ones_, b_.y, ones_, sm.ffn_norm, eps, b_.cur);
        if (ov) {
            moe_finish_async(il, T);
        } else {
            moe(il, T);
        }
        kg::hc_write_read(st_, b_.mres, (int) T, 1, (int) E, ones_, ones_, b_.y, ones_, mtp_on_norm_, eps, h);
    }
    // Fast KV-only MTP catchup: computes ONLY layer n_layer's K, V, and indexer-K cache rows for positions i0..i0+T-1.
    // The MQA attention output and MoE FFN of layer n_layer are never consumed by catchup (only s.attn[n_layer]
    // persists across steps; drafting always starts from s.mtp_h via mtp_block()).
    void mtp_block_kv_only(dev_seq & s, int64_t i0, int64_t T, const float * emb, const float * h) {
        const int64_t E = hp_.n_embd, D = hp_.head_dim, ID = hp_.idx_dim;
        const uint32_t il = hp_.n_layer;
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const float eps = hp_.rms_eps;
        kg::hc_read(st_, emb, (int) T, 1, (int) E, ones_, mtp_ne_, eps, b_.cur);
        kg::hc_read(st_, h, (int) T, 1, (int) E, ones_, mtp_nh_, eps, b_.xn);
        kg::concat_rows(st_, b_.cur, b_.xn, (int) T, (int) E, b_.S);
        mm(mtp_eh_, b_.S, 2 * E, T, b_.mres, E);
        kg::hc_read(st_, b_.mres, (int) T, 1, (int) E, ones_, sm.attn_norm, eps, b_.cur);
        dev_attn & c = s.attn[il];
        const int32_t * dp = dpos_;
        x8_shared(b_.cur);
        bool packed = false;
        if (T <= 8 && d.wk.type == q4::T_Q8_0 && d.wv.type == q4::T_Q8_0 && d.idx_k.type == q4::T_Q8_0 &&
            d.wk.data && d.wv.data && d.idx_k.data) {
            kg::q8_pack_desc pk{};
            pk.n_mats = 3;
            pk.n_in = (int) E;
            pk.rb = d.wk.row_bytes;
            pk.w[0] = d.wk.data;    pk.y[0] = b_.kt;  pk.n_out[0] = d.wk.n_out;    pk.ldy[0] = (int) D;
            pk.w[1] = d.wv.data;    pk.y[1] = b_.vt;  pk.n_out[1] = d.wv.n_out;    pk.ldy[1] = (int) D;
            pk.w[2] = d.idx_k.data; pk.y[2] = b_.ikt; pk.n_out[2] = d.idx_k.n_out; pk.ldy[2] = (int) ID;
            pk.row_off[0] = 0;
            for (int m = 0; m < 3; ++m) pk.row_off[m + 1] = pk.row_off[m] + pk.n_out[m];
            packed = kg::gemv_q8_pack(st_, pk, b_.cur, (int) E, (int) T, T == 1 ? b_.x8 : x8n_);
        }
        if (!packed) {
            mm(d.wk, b_.cur, E, T, b_.kt, D);
            mm(d.wv, b_.cur, E, T, b_.vt, D);
            mm(d.idx_k, b_.cur, E, T, b_.ikt, ID);
        }
        x8_shared(nullptr);
        kg::layer_norm(st_, b_.ikt, (int) ID, b_.ikt, (int) T, (int) ID, sm.ikn, sm.ikb, hp_.ln_eps);
        kg::quant_rows(st_, b_.kt, (int) T, (int) D, c.k, c.ks, (int) i0, dp);
        kg::quant_rows(st_, b_.vt, (int) T, (int) D, c.v, c.vs, (int) i0, dp);
        kg::quant_rows(st_, b_.ikt, (int) T, (int) ID, c.ik, c.iks, (int) i0, dp);
    }
    // after a step of T inputs from n0: the pairs (input n0 + j, row n0 + j - 1), j = 0 .. T - 1 (none before 0)
    void mtp_catchup(dev_seq & s, int64_t n0, int64_t T) {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, head_read_, out_norm_, hp_.rms_eps, b_.hm + E);
        ops_->copy(L_, b_.hm, s.mtp_h, 4ull * E);
        ops_->copy(L_, s.mtp_h, b_.hm + T * E, 4ull * E);
        if (verify_) {
            ops_->copy(L_, win_h_, b_.hm + E, 4ull * T * E);
        }
        const int64_t j0 = n0 == 0 ? 1 : 0;
        if (T > j0) {
            static const bool full_cu = std::getenv("NC_MTP_FULL_CATCHUP") && std::atoi(std::getenv("NC_MTP_FULL_CATCHUP")) != 0;
            const auto t0 = mtpt_ ? (ops_->sync(L_), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
            if (full_cu) {
                mtp_block(s, n0 - 1 + j0, T - j0, b_.emb + j0 * E, b_.hm + j0 * E);
            } else {
                mtp_block_kv_only(s, n0 - 1 + j0, T - j0, b_.emb + j0 * E, b_.hm + j0 * E);
            }
            if (mtpt_ && T <= 8) {
                ops_->sync(L_);
                mtpt_cu_[T] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                ++mtpt_cn_[T];
            }
        }
    }
    // one draft step: the pair (tok, h) at position s.n - 1 + k; the row of logits into h_.logits
    void mtp_draft_step(dev_seq & s, int32_t tok, int k, bool row) {
        const int64_t E = hp_.n_embd, nv = hp_.n_vocab;
        // Lossless MTP draft vocabulary subset (NC_MTP_VOCAB): exact rejection sampling keeps target p(t) exact even
        // when q(t) = 0 for tail tokens >= draft_nv, halving draft head GEMV and D2H transfer.
        const int64_t draft_nv = (mtp_vocab_ > 0 && mtp_vocab_ < nv) ? mtp_vocab_ : nv;
        q4_wdesc ow = out_;
        ow.n_out = (int32_t) draft_nv;
        const gguf_tensor * emb = m_.tok_embd();
        const auto tw = std::chrono::steady_clock::now();
        ops_->sync(L_);
        if (mtpt_) {
            mtpt_wait_[k == 0] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        }
        b_ = b_small_;
        q4::dequantize_row(emb->type, emb->data + (uint64_t) tok * q4::row_bytes(emb->type, E), h_.emb, E);
        ops_->copy(L_, b_.emb, h_.emb, 4ull * E);
        const int64_t pos = s.n - 1 + k;
        if (use_graph() && !mtpt_) {
            h_.pos[0] = (int32_t) pos;
            ops_->copy(L_, b_.dpos, h_.pos, 4);
            int64_t cap = 256;
            while (cap < pos + 1) {
                cap *= 2;
            }
            cap = std::min<int64_t>(cap, info_.n_ctx);
            const draft_gkey key{&s, cap, k == 0, draft_nv};
            auto it = draft_graphs_.find(key);
            if (it == draft_graphs_.end()) {
                dpos_ = b_.dpos;
                cap_ = cap;
                ops_->graph_begin(L_);
                try {
                    if (k == 0) {
                        ops_->copy(L_, b_.hm, s.mtp_h, 4ull * E);
                    }
                    mtp_block(s, pos, 1, b_.emb, b_.hm);
                    mm(ow, b_.hm, E, 1, b_.logits, draft_nv);
                    kg::top1(st_, b_.logits, (int) draft_nv, b_.dwts);
                } catch (...) {
                    dpos_ = nullptr;
                    (void) ops_->graph_end(L_);
                    throw;
                }
                dpos_ = nullptr;
                it = draft_graphs_.emplace(key, ops_->graph_end(L_)).first;
            }
            ops_->graph_launch(L_, it->second);
            if (row) {
                ops_->copy(L_, h_.logits, b_.logits, 4ull * draft_nv);
                ops_->copy(L_, (float *) (h_.pos + 4), b_.dwts, 12);
            } else {
                ops_->copy(L_, h_.logits, b_.dwts, 12);
            }
            ops_->sync(L_);
            if (direct_ && hp_.is_moe(hp_.n_layer)) {
                const int32_t * sl = h_.selring + (size_t) hp_.n_layer * 8 * hp_.n_expert_used;
                mtp_draft_sel_.insert(mtp_draft_sel_.end(), sl, sl + hp_.n_expert_used);
            }
            return;
        }
        if (k == 0) {
            ops_->copy(L_, b_.hm, s.mtp_h, 4ull * E);
        }
        const auto t0 = mtpt_ ? (ops_->sync(L_), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
        mtp_block(s, pos, 1, b_.emb, b_.hm);
        if (mtpt_) {
            ops_->sync(L_);
            const auto t1 = std::chrono::steady_clock::now();
            mtpt_blk_ += std::chrono::duration<double>(t1 - t0).count();
            mm(ow, b_.hm, E, 1, b_.logits, draft_nv);
            ops_->sync(L_);
            mtpt_head_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            ++mtpt_dn_;
        } else {
            mm(ow, b_.hm, E, 1, b_.logits, draft_nv);
        }
        kg::top1(st_, b_.logits, (int) draft_nv, b_.dwts);
        if (row) {
            ops_->copy(L_, h_.logits, b_.logits, 4ull * draft_nv);
            ops_->copy(L_, (float *) (h_.pos + 4), b_.dwts, 12);
        } else {
            ops_->copy(L_, h_.logits, b_.dwts, 12);
        }
        ops_->sync(L_);
        if (direct_ && hp_.is_moe(hp_.n_layer)) {
            const int32_t * sl = h_.selring + (size_t) hp_.n_layer * 8 * hp_.n_expert_used;
            mtp_draft_sel_.insert(mtp_draft_sel_.end(), sl, sl + hp_.n_expert_used);
        }
    }
    static float top_p(const float * l, int64_t n, int32_t & arg) {
        const float * m = std::max_element(l, l + n);
        arg = (int32_t) (m - l);
        double z = 0;
        for (int64_t i = 0; i < n; ++i) {
            z += std::exp((double) (l[i] - *m));
        }
        return (float) (1.0 / z);
    }
    int32_t mtp_room(const dev_seq & s, int32_t n_max) const {
        // the verify step (the pending token and the drafts) stays a decode step: its buffers, no prompt arena
        return (int32_t) std::max<int64_t>(0, std::min<int64_t>({(int64_t) n_max, small_T_ - 1, info_.n_ctx - s.n - 1}));
    }

  public:
    int32_t draft(int32_t sid, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return draft_p(sid, last, n_max, p_min, out, p);
    }
    int32_t draft_p(int32_t sid, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        out.clear();
        p_out.clear();
        dev_seq & s = at(sid);
        if (!mtp_on_ || s.n == 0) {
            return 0;
        }
        n_max = mtp_room(s, n_max);
        int32_t tok = last;
        for (int32_t k = 0; k < n_max; ++k) {
            mtp_draft_step(s, tok, k, false);
            const int32_t a = (int32_t) h_.logits[0];
            const float p = 1.0f / h_.logits[2];
            if (p < p_min) {
                break;
            }
            out.push_back(a);
            p_out.push_back(p);
            tok = a;
        }
        return (int32_t) out.size();
    }
    bool draft_row(int32_t sid, int32_t last, bool first, std::vector<float> & row, float & p_top) override {
        dev_seq & s = at(sid);
        if (!mtp_on_ || s.n == 0) {
            return false;
        }
        draft_k_ = first ? 0 : draft_k_ + 1;
        if (draft_k_ >= mtp_room(s, SPEC_ROWS)) {
            return false;
        }
        mtp_draft_step(s, last, draft_k_, true);
        const int64_t nv = hp_.n_vocab;
        const int64_t draft_nv = (mtp_vocab_ > 0 && mtp_vocab_ < nv) ? mtp_vocab_ : nv;
        row.resize((size_t) nv);
        std::memcpy(row.data(), h_.logits, 4ull * (size_t) draft_nv);
        if (draft_nv < nv) {
            std::fill(row.begin() + (size_t) draft_nv, row.end(), -1e9f);
        }
        const float * tp = (const float *) (h_.pos + 4);
        p_top = (std::isfinite(tp[2]) && tp[2] > 0.0f) ? (1.0f / tp[2]) : 0.0f;
        return true;
    }

  private:
    // the background moves: wait for their copies and switch the table to them
    void pend_resolve() {
        if (pend_.empty()) {
            return;
        }
        kg::stream_sync(cs_);
        const int64_t NE = hp_.n_expert;
        int n_upd = 0;
        for (const auto & [sl, key] : pend_) {
            slot_of_[(size_t) key] = sl;
            pend_key_[(size_t) key] = 0;
            uint8_t * dst = slot_ptr(sl);
            const size_t i0 = (size_t) (key / NE) * 2 * NE + (size_t) (key % NE);
            htab_[i0] = dst;
            htab_[i0 + NE] = dst + max_up_bytes_;
            h_.upd_idx[n_upd] = (int32_t) i0;
            h_.upd_val[n_upd++] = dst;
            h_.upd_idx[n_upd] = (int32_t) (i0 + NE);
            h_.upd_val[n_upd++] = dst + max_up_bytes_;
            if (n_upd + 2 > k_upd_cap) {
                flush_upd(n_upd);
                n_upd = 0;
            }
        }
        pend_.clear();
        flush_upd(n_upd);
    }

    // ---- the prompt's expert copies ahead of their layers
    //
    // A long step (pf_min_ inputs or more) reads nearly every expert of every layer, so the ones not in VRAM are
    // copied into the stream ring on a copy stream in layer order, ahead of the products: the copies of the next
    // layers run while this one computes. A ring slot is taken again only after the layer that read it has recorded
    // its done event (the copy stream waits for it).
    void pf_init() {
        cs_ = kg::stream_new();
        ms_ = kg::stream_new();
        ms_fork_ = kg::event_new_sync();
        ms_done_ = kg::event_new_sync();
        xpf_ev_ = kg::event_new_sync();
        pf_route_ev_ = kg::event_new_sync();
        pf_idx_ev_[0] = kg::event_new_sync();
        pf_idx_ev_[1] = kg::event_new_sync();
        moe_overlap_ = !std::getenv("NC_NO_OVERLAP") || std::atoi(std::getenv("NC_NO_OVERLAP")) == 0;
        pf_ready_.assign(hp_.n_all(), nullptr);
        pf_done_.assign(hp_.n_all(), nullptr);
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            pf_ready_[il] = kg::event_new_sync();
            pf_done_[il] = kg::event_new_sync();
        }
        pf_done_step_.assign(hp_.n_all(), 0);
        pf_waited_step_.assign(hp_.n_all(), 0);
        pf_slot_.assign((size_t) hp_.n_all() * hp_.n_expert, -1);
        ring_owner_.assign((size_t) stream_n_, -1);
        pf_min_ = std::getenv("NC_PF_MIN") ? std::atoll(std::getenv("NC_PF_MIN")) : 512;
        pend_ev_ = kg::event_new_sync();
        tbl_ev_ = kg::event_new_sync();
        pend_key_.assign((size_t) hp_.n_all() * hp_.n_expert, 0);
    }
    void pf_start(int64_t T) {
        pf_on_ = direct_ && !fakehit_ && cs_ && pf_min_ > 0 && T >= pf_min_;
        if (!pf_on_) {
            return;
        }
        pend_resolve();  // ensure cs_ has finished any prior background cache moves before prefill streaming
        std::fill(pf_slot_.begin(), pf_slot_.end(), -1);
        std::fill(ring_owner_.begin(), ring_owner_.end(), -1);  // (the last step is done: forward synced)
        pf_queue_.clear();
        static const bool full_cu = std::getenv("NC_MTP_FULL_CATCHUP") && std::atoi(std::getenv("NC_MTP_FULL_CATCHUP")) != 0;
        const uint32_t pf_layers = full_cu ? hp_.n_all() : hp_.n_layer;
        for (uint32_t il = 0; il < pf_layers; ++il) {
            if (!hp_.is_moe(il) || !dl_[il].up_exps) {
                continue;
            }
            for (int64_t e = 0; e < hp_.n_expert; ++e) {
                if (slot_of_[(size_t) il * hp_.n_expert + e] < 0) {
                    pf_queue_.push_back({il, (int32_t) e});
                }
            }
            pf_queue_.push_back({il, -1});  // the layer's end: its ready event
        }
        pf_qi_ = 0;
        ring_head_ = 0;
        // the copy stream starts after what the compute stream has queued (the last step's cache moves)
        kg::event_record(st_, pf_done_[0]);
        kg::stream_wait(cs_, pf_done_[0]);
        pf_pump(-1);
    }
    // Queue the copies the ring has room for, coalescing contiguous uncached expert runs into single large DMAs.
    void pf_pump(int need) {
        const int64_t NE = hp_.n_expert;
        const uint64_t max_dn = slot_bytes_ - max_up_bytes_;
        while (pf_qi_ < pf_queue_.size()) {
            const auto [il, e] = pf_queue_[pf_qi_];
            if (e < 0) {
                kg::event_record(cs_, pf_ready_[il]);
                ++pf_qi_;
                continue;
            }
            const int64_t sl0 = ring_head_;
            const int owner0 = ring_owner_[(size_t) sl0];
            if (owner0 >= 0 && pf_done_step_[owner0] != step_) {
                if (need >= 0 && (int) il <= need) {
                    throw error(strf("the stream ring (%lld slots) is too small for layer %u's copies",
                                     (long long) stream_n_, il));
                }
                return;  // the slot's layer has not run yet: later
            }
            const uint64_t ub = up_bytes(il), db = down_bytes(il);
            const bool can_batch = (ub == max_up_bytes_ && db == max_dn);
            int64_t run = 1;
            if (can_batch) {
                while (run < 64 && pf_qi_ + (size_t) run < pf_queue_.size() && sl0 + run < stream_n_) {
                    const auto [il2, e2] = pf_queue_[pf_qi_ + (size_t) run];
                    if (il2 != il || e2 != e + run) {
                        break;
                    }
                    const int ow2 = ring_owner_[(size_t) (sl0 + run)];
                    if (ow2 >= 0 && pf_done_step_[ow2] != step_) {
                        break;
                    }
                    ++run;
                }
            }
            for (int64_t k = 0; k < run; ++k) {
                const int ow = ring_owner_[(size_t) (sl0 + k)];
                if (ow >= 0 && pf_waited_step_[ow] != step_) {
                    kg::stream_wait(cs_, pf_done_[ow]);
                    pf_waited_step_[ow] = step_;
                }
            }
            const dlayer & d = dl_[il];
            kg::copy_h2d(cs_, stream_up_ + (uint64_t) sl0 * max_up_bytes_, d.up_exps->data + (uint64_t) e * ub,
                         (uint64_t) run * ub);
            kg::copy_h2d(cs_, stream_dn_ + (uint64_t) sl0 * max_dn, d.down_exps->data + (uint64_t) e * db,
                         (uint64_t) run * db);
            for (int64_t k = 0; k < run; ++k) {
                pf_slot_[(size_t) il * NE + (size_t) (e + k)] = (int32_t) (sl0 + k);
                ring_owner_[(size_t) (sl0 + k)] = (int) il;
            }
            ring_head_ = (sl0 + run) % stream_n_;
            pf_copies_ += (uint64_t) run;
            pf_qi_ += (size_t) run;
        }
    }

    // the dead lent slots whose set's sequence is shorter than their limit by the margin: free again
    void revive() {
        for (size_t i = 0; i < lent_ptr_.size(); ++i) {
            if (lent_dead_[i] && (lent_set_[i] < 0 ? !arena_busy_
                                                   : lent_limit_[i] >= set_len(lent_set_[i]) + k_lend_margin)) {
                lent_dead_[i] = 0;
                free_slots_.insert(free_slots_.begin(), (int32_t) (n_slots_ + (int64_t) i));
            }
        }
    }
    void clear(dev_seq & s) {
        s.n = 0;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                ops_->fill(L_, s.recr[il].conv, 0, 4 * hp_.conv_state_floats());
                ops_->fill(L_, s.recr[il].s, 0, 4 * hp_.ssm_state_floats());
            }
        }
    }
    dev_seq & at(int32_t s) {
        const auto it = seqs_.find(s);
        if (it == seqs_.end()) {
            throw error(strf("no sequence %d", s));
        }
        return it->second;
    }
    const dev_seq & at(int32_t s) const {
        const auto it = seqs_.find(s);
        if (it == seqs_.end()) {
            throw error(strf("no sequence %d", s));
        }
        return it->second;
    }

    // ---- the forward pass

    void mm(const q4_wdesc & w, const float * x, int64_t ldx, int64_t T, float * y, int64_t ldy) {
        if (T == 1 && gemv1_ && w.data) {
            // inside an x8 scope (x8_shared) the products of its x quantize it once, the first of them
            const bool ready = x8_x_ == x && x8_n_ == w.n_in && x8_T_ == 1;
            if (kg::gemv1(st_, w.type, w.data, w.row_bytes, w.n_in, w.n_out, x, y, b_.x8, ready)) {
                if (x8_scope_ == x) {
                    x8_x_ = x;
                    x8_n_ = w.n_in;
                    x8_T_ = 1;
                }
                return;
            }
        }
        if (T >= 2 && T <= 8 && w.data) {
            const bool ready = x8_x_ == x && x8_n_ == w.n_in && x8_T_ == T && ldx == w.n_in;
            if (kg::gemvn(st_, w.type, w.data, w.row_bytes, w.n_in, w.n_out, x, (int) ldx, (int) T, y, (int) ldy, x8n_, ready)) {
                if (x8_scope_ == x && ldx == w.n_in) {
                    x8_x_ = x;
                    x8_n_ = w.n_in;
                    x8_T_ = T;
                }
                return;
            }
        }
        // Prefill (T > 8): exact pure-FP32 tiled 128x64 SGEMM for F32 weights (e.g. MoE router gate_inp).
        if (T > 8 && w.type == q4::T_F32 && w.data &&
            kg::gemm_f32(st_, (const float *) w.data, w.n_in, w.n_out, x, (int) ldx, (int) T, y, (int) ldy)) {
            return;
        }
        // Prefill (T > 8): tiled 128x64 sdot4 Q8_0 GEMM reusing idle b_.logits scratch (never when writing b_.logits;
        // inputs of n_embd: the step's own b_.xq8, which holds a whole prompt step)
        if (T > 8 && w.type == q4::T_Q8_0 && w.data && y != b_.logits && b_.logits != nullptr) {
            const uint64_t row_q = (uint64_t) w.n_in + (uint64_t) (w.n_in / 32) * 4ull;
            static const bool xq8_on = !std::getenv("NC_XQ8") || std::atoi(std::getenv("NC_XQ8")) != 0;
            const bool own = xq8_on && b_.xq8 && w.n_in == hp_.n_embd && (uint64_t) T * row_q + 256ull <= b_.xq8_bytes;
            void * scr = own ? (void *) b_.xq8 : (void *) b_.logits;
            const uint64_t sbytes = own ? b_.xq8_bytes : 4ull * (uint64_t) k_head_rows * (uint64_t) hp_.n_vocab;
            const bool fits_one = (uint64_t) T * row_q + 256ull <= sbytes;
            const bool ready = fits_one && x8_x_ == x && x8_n_ == w.n_in && x8_T_ == T && ldx == w.n_in;
            if (kg::gemm_q8_0(st_, w.data, w.row_bytes, w.n_in, w.n_out, x, (int) ldx, (int) T, y, (int) ldy,
                              scr, sbytes, ready)) {
                if (fits_one && x8_scope_ == x && ldx == w.n_in) {
                    x8_x_ = x;
                    x8_n_ = w.n_in;
                    x8_T_ = T;
                }
                return;
            }
        }
        q4a_mm a;
        a.w = w;
        a.x = x;
        a.ldx = (int32_t) ldx;
        a.y = y;
        a.ldy = (int32_t) ldy;
        a.T = (int32_t) T;
        ops_->mm(L_, a);
    }
    void mm_ex(const q4_wdesc & w, const float * x, int64_t ldx, int64_t T, float * y, int64_t ldy,
               float relu_c, bool add_y) {
        if (T == 1 && gemv1_ && w.data) {
            const bool ready = x8_x_ == x && x8_n_ == w.n_in && x8_T_ == 1;
            if (kg::gemv1(st_, w.type, w.data, w.row_bytes, w.n_in, w.n_out, x, y, b_.x8, ready, relu_c, add_y)) {
                if (x8_scope_ == x) {
                    x8_x_ = x;
                    x8_n_ = w.n_in;
                    x8_T_ = 1;
                }
                return;
            }
        }
        if (T >= 2 && T <= 8 && w.data) {
            const bool ready = x8_x_ == x && x8_n_ == w.n_in && x8_T_ == T && ldx == w.n_in;
            if (kg::gemvn(st_, w.type, w.data, w.row_bytes, w.n_in, w.n_out, x, (int) ldx, (int) T, y, (int) ldy,
                          x8n_, ready, relu_c, add_y)) {
                if (x8_scope_ == x && ldx == w.n_in) {
                    x8_x_ = x;
                    x8_n_ = w.n_in;
                    x8_T_ = T;
                }
                return;
            }
        }
        if (T > 8 && w.type == q4::T_Q8_0 && w.data && y != b_.logits && b_.logits != nullptr) {
            const uint64_t row_q = (uint64_t) w.n_in + (uint64_t) (w.n_in / 32) * 4ull;
            static const bool xq8_on = !std::getenv("NC_XQ8") || std::atoi(std::getenv("NC_XQ8")) != 0;
            const bool own = xq8_on && b_.xq8 && w.n_in == hp_.n_embd && (uint64_t) T * row_q + 256ull <= b_.xq8_bytes;
            void * scr = own ? (void *) b_.xq8 : (void *) b_.logits;
            const uint64_t sbytes = own ? b_.xq8_bytes : 4ull * (uint64_t) k_head_rows * (uint64_t) hp_.n_vocab;
            const bool fits_one = (uint64_t) T * row_q + 256ull <= sbytes;
            const bool ready = fits_one && x8_x_ == x && x8_n_ == w.n_in && x8_T_ == T && ldx == w.n_in;
            if (kg::gemm_q8_0(st_, w.data, w.row_bytes, w.n_in, w.n_out, x, (int) ldx, (int) T, y, (int) ldy,
                              scr, sbytes, ready, relu_c, add_y)) {
                if (fits_one && x8_scope_ == x && ldx == w.n_in) {
                    x8_x_ = x;
                    x8_n_ = w.n_in;
                    x8_T_ = T;
                }
                return;
            }
        }
        float * dst = add_y ? b_.tmp : y;
        mm(w, x, ldx, T, dst, ldy);
        if (relu_c > 0.0f) {
            kg::relu2(st_, dst, T * ldy, relu_c);
        } else if (relu_c < 0.0f) {
            kg::relu2(st_, dst, T * ldy, 0.0f);
        }
        if (add_y) {
            kg::add(st_, y, dst, T * ldy);
        }
    }
    q4_wdesc rows_w(const uint8_t * p, const gguf_tensor * t) const {
        q4_wdesc w;
        w.type = t->type;
        w.n_in = (int32_t) t->ne[0];
        w.n_out = (int32_t) t->ne[1];
        w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
        w.data = p;
        return w;
    }
    q4_wdesc slot_w(int32_t s, const gguf_tensor * t, uint64_t off) const {
        q4_wdesc w;
        w.type = t->type;
        w.n_in = (int32_t) t->ne[0];
        w.n_out = (int32_t) t->ne[1];
        w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
        w.data = slots_ + (uint64_t) s * slot_bytes_ + off;
        return w;
    }

    // the products of one x in a row: x8_shared(x) before them, x8_shared(nullptr) after (nothing may write x between)
    void x8_shared(const float * x) {
        x8_scope_ = x;
        x8_x_ = nullptr;
        x8_n_ = 0;
        x8_T_ = 0;
    }

    void gdp(uint32_t il, dev_recr & st, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, h = hp_.ssm_heads, dd = hp_.ssm_state, v = hp_.ssm_v(), r = hp_.ssm_r;
        const int64_t C = hp_.ssm_channels(), K = hp_.ssm_conv;
        const int64_t nq = h * dd, nk = h * dd * r;
        x8_shared(b_.cur);
        bool packed_ok = false;
        if (T <= 8 && d.wq.type == q4::T_Q8_0 && d.wk.type == q4::T_Q8_0 && d.wv.type == q4::T_Q8_0 &&
            d.beta.type == q4::T_Q8_0 && d.alpha.type == q4::T_Q8_0 && d.wg.type == q4::T_Q8_0 &&
            d.wq.data && d.wk.data && d.wv.data && d.beta.data && d.alpha.data && d.wg.data) {
            kg::q8_pack_desc pk{};
            pk.n_mats = 6;
            pk.n_in = (int) E;
            pk.rb = d.wq.row_bytes;
            pk.w[0] = d.wq.data;    pk.y[0] = b_.qkv;           pk.n_out[0] = d.wq.n_out;    pk.ldy[0] = (int) C;
            pk.w[1] = d.wk.data;    pk.y[1] = b_.qkv + nq;      pk.n_out[1] = d.wk.n_out;    pk.ldy[1] = (int) C;
            pk.w[2] = d.wv.data;    pk.y[2] = b_.qkv + nq + nk; pk.n_out[2] = d.wv.n_out;    pk.ldy[2] = (int) C;
            pk.w[3] = d.beta.data;  pk.y[3] = b_.beta;          pk.n_out[3] = d.beta.n_out;  pk.ldy[3] = (int) (h * r);
            pk.w[4] = d.alpha.data; pk.y[4] = b_.alpha;         pk.n_out[4] = d.alpha.n_out; pk.ldy[4] = (int) h;
            pk.w[5] = d.wg.data;    pk.y[5] = b_.gate;          pk.n_out[5] = d.wg.n_out;    pk.ldy[5] = (int) (h * v);
            pk.row_off[0] = 0;
            for (int m = 0; m < 6; ++m) pk.row_off[m + 1] = pk.row_off[m] + pk.n_out[m];
            packed_ok = kg::gemv_q8_pack(st_, pk, b_.cur, (int) E, (int) T, T == 1 ? b_.x8 : x8n_);
        }
        if (!packed_ok) {
            mm(d.wq, b_.cur, E, T, b_.qkv, C);
            mm(d.wk, b_.cur, E, T, b_.qkv + nq, C);
            mm(d.wv, b_.cur, E, T, b_.qkv + nq + nk, C);
            mm(d.beta, b_.cur, E, T, b_.beta, h * r);
            mm(d.alpha, b_.cur, E, T, b_.alpha, h);
            mm(d.wg, b_.cur, E, T, b_.gate, h * v);
        }
        x8_shared(nullptr);
        mark(ph_gmm);
        float * hist = nullptr;
        if (verify_) {
            // a verify window: the conv window before, the step's inputs and the states after each input
            ops_->copy(L_, win_conv_[il], st.conv, 4 * hp_.conv_state_floats());
            ops_->copy(L_, win_x_[il], b_.qkv, 4ull * T * C);
            hist = win_s_[il];
        }
        if (!hist && kg::gdp_conv_scan(st_, b_.qkv, (int) T, (int) C, (int) K, st.conv, sm.conv1d, (int) h, (int) dd,
                                       (int) v, (int) r, b_.beta, b_.alpha, sm.dt_b, sm.ssm_a, hp_.ssm_decay_min, st.s,
                                       b_.gout)) {
            mark(ph_gscan);
        } else {
            kg::conv_silu(st_, b_.qkv, (int) T, (int) C, (int) K, st.conv, sm.conv1d, b_.mixed);
            mark(ph_gconv);
            kg::gdp_scan(st_, b_.mixed, (int) T, (int) C, (int) h, (int) dd, (int) v, (int) r, b_.beta, b_.alpha,
                         sm.dt_b, sm.ssm_a, hp_.ssm_decay_min, st.s, b_.gout, hist);
            mark(ph_gscan);
        }
        kg::gate_norm(st_, b_.gout, b_.gate, (int) T, (int) h, (int) v, sm.ssm_norm, hp_.rms_eps);
        mm(d.wo, b_.gout, h * v, T, b_.y, E);
    }

    // one attention layer over T inputs at positions n0 .. n0 + T - 1. In a graph capture (dpos_ set) the position is
    // read on the device and the key count is bounded by cap_ (the grids' and the score rows' size)
    void mqa(uint32_t il, dev_attn & c, int64_t n0, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, H = hp_.n_head, D = hp_.head_dim, ID = hp_.idx_dim, IH = hp_.idx_n_head;
        const int32_t * dp = dpos_;
        x8_shared(b_.cur);
        bool mqa_packed = false;
        if (T <= 8 && d.wq.type == q4::T_Q8_0 && d.wk.type == q4::T_Q8_0 && d.wv.type == q4::T_Q8_0 &&
            d.idx_k.type == q4::T_Q8_0 && d.wq.data && d.wk.data && d.wv.data && d.idx_k.data) {
            kg::q8_pack_desc pk{};
            pk.n_mats = 4;
            pk.n_in = (int) E;
            pk.rb = d.wq.row_bytes;
            pk.w[0] = d.wq.data;    pk.y[0] = b_.q;   pk.n_out[0] = d.wq.n_out;    pk.ldy[0] = (int) (H * D);
            pk.w[1] = d.wk.data;    pk.y[1] = b_.kt;  pk.n_out[1] = d.wk.n_out;    pk.ldy[1] = (int) D;
            pk.w[2] = d.wv.data;    pk.y[2] = b_.vt;  pk.n_out[2] = d.wv.n_out;    pk.ldy[2] = (int) D;
            pk.w[3] = d.idx_k.data; pk.y[3] = b_.ikt; pk.n_out[3] = d.idx_k.n_out; pk.ldy[3] = (int) ID;
            pk.row_off[0] = 0;
            for (int m = 0; m < 4; ++m) pk.row_off[m + 1] = pk.row_off[m] + pk.n_out[m];
            mqa_packed = kg::gemv_q8_pack(st_, pk, b_.cur, (int) E, (int) T, T == 1 ? b_.x8 : x8n_);
        }
        if (!mqa_packed) {
            mm(d.wq, b_.cur, E, T, b_.q, H * D);
            // K, V and the indexer key in FP32, then into the int8 cache
            mm(d.wk, b_.cur, E, T, b_.kt, D);
            mm(d.wv, b_.cur, E, T, b_.vt, D);
            mm(d.idx_k, b_.cur, E, T, b_.ikt, ID);
        }
        x8_shared(nullptr);
        kg::layer_norm(st_, b_.ikt, (int) ID, b_.ikt, (int) T, (int) ID, sm.ikn, sm.ikb, hp_.ln_eps);
        kg::quant_rows(st_, b_.kt, (int) T, (int) D, c.k, c.ks, (int) n0, dp);
        kg::quant_rows(st_, b_.vt, (int) T, (int) D, c.v, c.vs, (int) n0, dp);
        kg::quant_rows(st_, b_.ikt, (int) T, (int) ID, c.ik, c.iks, (int) n0, dp);
        const int64_t n_kv = dp ? cap_ : n0 + T, top = hp_.idx_top_k;
        const int ncap = dp ? (int) cap_ : 0;
        const bool sparse = n_kv > top;  // the mask keeps every key of a row with at most top_k of them
        if (sparse) {
            kg::layer_norm(st_, b_.cur, (int) E, b_.xn, (int) T, (int) E, sm.iqn, sm.iqb, hp_.ln_eps);
            mm(d.idx_q_b, b_.xn, E, T, b_.iq, IH * ID);
            mm(d.idx_proj, b_.cur, E, T, b_.iw, IH);
        }
        // the inputs in blocks whose scores (attention and indexer) fit the buffers; flash attention skips b_.sc
        static const bool flash_ok = !std::getenv("NC_FLASH") || std::atoi(std::getenv("NC_FLASH")) != 0;
        const bool will_flash = flash_ok && dp == nullptr && T >= 16 && H == 16 && D == 256;
        // decode steps (and the shortest prompts): the attention over the kept keys' lists, not the whole context
        static const bool compact_ok = !std::getenv("NC_ATT_COMPACT") || std::atoi(std::getenv("NC_ATT_COMPACT")) != 0;
        const bool compact = compact_ok && sparse && b_.kidx != nullptr && (dp != nullptr || T < 16);
        const int64_t per_t = H * (compact ? top : n_kv);
        const int64_t tb_sc = will_flash ? T : (b_.sc_n / per_t);
        const int64_t tb = std::max<int64_t>(
            1, std::min<int64_t>({T, tb_sc, b_.isc_n / n_kv, compact ? b_.kidx_t : T}));
        const float scale = 1.0f / std::sqrt((float) D);
        // a prompt step's sparse attention from the kept keys' lists (2048 inputs' lists at a time in keep's room, their
        // scores in blocks of the score buffer) instead of the mask: the same products, without the flash pass over
        // every key of the context for each 4 inputs, and in launches of 2048 inputs, not the score buffer's few
        static const bool pf_list_ok = !std::getenv("NC_PF_LIST") || std::atoi(std::getenv("NC_PF_LIST")) != 0;
        const int64_t pf_s = b_.pcnt ? std::min<int64_t>(T, b_.isc_n / 4 / std::max<int64_t>(1, top)) : 0;
        if (pf_list_ok && sparse && will_flash && pf_s > 0 && kg::attn_flash_list_ok((int) H, (int) D)) {
            int32_t * lidx = (int32_t *) b_.keep;
            for (int64_t s0 = 0; s0 < T; s0 += pf_s) {
                const int64_t ns = std::min(pf_s, T - s0);
                const int64_t tbs = std::max<int64_t>(1, std::min<int64_t>(ns, b_.isc_n / n_kv));
                for (int64_t t0 = s0; t0 < s0 + ns; t0 += tbs) {
                    const int64_t nt = std::min(tbs, s0 + ns - t0);
                    kg::idx_score(st_, b_.iq + t0 * IH * ID, b_.iw + t0 * IH, (int) nt, (int) IH, (int) ID, c.ik, c.iks,
                                  (int) (n0 + t0), 1.0f / std::sqrt((float) (ID * IH)), b_.isc, (int) n_kv);
                    kg::topk_mask(st_, b_.isc, (int) nt, (int) n_kv, (int) (n0 + t0), (int) top, nullptr, (int) n_kv,
                                  nullptr, lidx + (t0 - s0) * top, b_.pcnt + (t0 - s0), (int) top);
                }
                kg::attn_flash_list(st_, b_.q + s0 * H * D, (int) ns, c.k, c.ks, c.v, c.vs, (int) (n0 + s0), scale, lidx,
                                    b_.pcnt, (int) top, b_.aout + s0 * H * D);
            }
            mm(d.wo, b_.aout, H * D, T, b_.y, E);
            return;
        }
        for (int64_t t0 = 0; t0 < T; t0 += tb) {
            const int64_t nt = std::min(tb, T - t0);
            if (sparse) {
                kg::idx_score(st_, b_.iq + t0 * IH * ID, b_.iw + t0 * IH, (int) nt, (int) IH, (int) ID, c.ik, c.iks,
                              (int) (n0 + t0), 1.0f / std::sqrt((float) (ID * IH)), b_.isc, (int) n_kv, dp, ncap);
                if (compact) {
                    kg::topk_mask(st_, b_.isc, (int) nt, (int) n_kv, (int) (n0 + t0), (int) top, nullptr, (int) n_kv, dp,
                                  b_.kidx, b_.kcnt, (int) top);
                    kg::attn_qk_idx(st_, b_.q + t0 * H * D, (int) nt, (int) H, (int) D, c.k, c.ks, b_.kidx, b_.kcnt,
                                    (int) top, b_.sc, (int) top);
                    kg::attn_softmax_cnt(st_, b_.sc, (int) nt, (int) H, (int) top, b_.kcnt, scale);
                    kg::attn_pv_idx(st_, b_.sc, (int) nt, (int) H, (int) top, b_.kidx, b_.kcnt, (int) top, c.v, c.vs,
                                    (int) D, b_.aout + t0 * H * D, b_.pvpart, k_pv_part);
                    continue;
                }
                kg::topk_mask(st_, b_.isc, (int) nt, (int) n_kv, (int) (n0 + t0), (int) top, b_.keep, (int) n_kv, dp);
            }
            if (dp == nullptr && nt >= 16 &&
                kg::attn_flash(st_, b_.q + t0 * H * D, (int) nt, (int) H, (int) D, c.k, c.ks, c.v, c.vs,
                               (int) (n0 + t0), scale, sparse ? b_.keep : nullptr, (int) n_kv, b_.aout + t0 * H * D)) {
                continue;
            }
            kg::attn_qk(st_, b_.q + t0 * H * D, (int) nt, (int) H, (int) D, c.k, c.ks, (int) (n0 + t0), b_.sc, (int) n_kv,
                        dp, ncap);
            kg::attn_softmax(st_, b_.sc, (int) nt, (int) H, (int) n_kv, (int) (n0 + t0), scale,
                             sparse ? b_.keep : nullptr, (int) n_kv, dp);
            kg::attn_pv(st_, b_.sc, (int) nt, (int) H, (int) n_kv, (int) (n0 + t0), c.v, c.vs, (int) D,
                        b_.aout + t0 * H * D, b_.pvpart, k_pv_part, dp, ncap);
        }
        mm(d.wo, b_.aout, H * D, T, b_.y, E);
    }

    void dense_ffn(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const int64_t E = hp_.n_embd, F = hp_.n_ff[il];
        const float rc = hp_.relu_clamp > 0.0f ? hp_.relu_clamp : -1.0f;
        mm_ex(d.ffn_up, b_.cur, E, T, b_.ffu, F, rc, false);
        mm(d.ffn_down, b_.ffu, F, T, b_.y, E);
    }

    // ---- the host stager (NC_HSTAGE, decode steps): the device publishes each MoE layer's routing (and its prediction
    // of the next MoE layer's) to the host; a host thread copies the missed experts over the bus with the DMA engine
    // into two alternating stage regions (the next layer's predicted ones while this layer computes) and patches the
    // layer's table; the compute stream waits for the layer's own copies only. The products are unchanged: the same
    // bytes, read from VRAM.
    void hs_alloc() {
        hs_on_ = std::getenv("NC_HSTAGE") && std::atoi(std::getenv("NC_HSTAGE")) != 0;
        if (!hs_on_) {
            return;
        }
        const int64_t NU = hp_.n_expert_used, L = hp_.n_layer;
        hs_n_ = std::getenv("NC_HS_N") ? std::max(4, std::atoi(std::getenv("NC_HS_N"))) : 32;
        // the next layer's predicted misses copied ahead (NC_HS_PF a layer at most; 0: none, the default - with the
        // bus already the limit at decode, the mispredicted copies cost more than the early ones save)
        hs_pf_ = std::getenv("NC_HS_PF") ? std::max(0, std::atoi(std::getenv("NC_HS_PF"))) : 0;
        hs_pf_ = std::min(hs_pf_, hs_n_);
        hs_land_ = std::getenv("NC_HS_LAND") ? std::max(0, std::atoi(std::getenv("NC_HS_LAND"))) : 0;
        for (int r = 0; r < 2; ++r) {
            hs_region_[r] = (uint8_t *) dalloc((uint64_t) hs_n_ * slot_bytes_);
        }
        hs_flags_h_ = (uint32_t *) kg::host_alloc_coherent(4ull * 2 * L);
        hs_flags_d_ = (uint32_t *) kg::host_device_ptr(hs_flags_h_);
        hs_sel_h_ = (int32_t *) kg::host_alloc_coherent(4ull * 2 * L * 8 * NU);
        hs_sel_d_ = (int32_t *) kg::host_device_ptr(hs_sel_h_);
        hs_patch_stride_ = 1 + 5 * 8 * (int) NU;
        hs_patch_h_ = (uint32_t *) kg::host_alloc_coherent(4ull * L * hs_patch_stride_);
        hs_patch_d_ = (uint32_t *) kg::host_device_ptr(hs_patch_h_);
        hs_done_h_ = (uint32_t *) kg::host_alloc_coherent(4ull * L);
        hs_done_d_ = (uint32_t *) kg::host_device_ptr(hs_done_h_);
        hs_ok_d_ = (uint32_t *) dalloc(4ull * L);
        hs_late_h_ = (uint32_t *) kg::host_alloc_coherent(64);
        *hs_late_h_ = 0;
        hs_late_d_ = (uint32_t *) kg::host_device_ptr(hs_late_h_);
        hs_timeout_ms_ = std::getenv("NC_HS_TIMEOUT_MS") ? std::atof(std::getenv("NC_HS_TIMEOUT_MS")) : 50.0;
        hs_tag_d_ = (uint32_t *) dalloc(64);
        hs_tag_h_ = (uint32_t *) dalloc(64, q4_mem::host_pinned);
        hs_psel_ = (int32_t *) dalloc(4ull * 8 * NU);
        hs_pwts_ = dfloats(8 * NU);
        hs_dm_ = std::getenv("NC_HS_PRIO") && std::atoi(std::getenv("NC_HS_PRIO")) == 0 ? kg::stream_new()
                                                                                     : kg::stream_new_high();
        hs_pre_.assign((size_t) L, {});
        hs_ord_.assign((size_t) L, 0);
        int o = 0;
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            if (hp_.is_moe(il)) {
                hs_ord_[il] = o++;
            }
        }
        hs_thr_ = std::thread([this]() { hs_loop(); });
        hs_watch_on_ = !std::getenv("NC_HS_WATCH") || std::atoi(std::getenv("NC_HS_WATCH")) != 0;
        if (hs_watch_on_) {
            hs_wd_ = std::thread([this]() { hs_watchdog(); });
        }
    }
    // a quiet trace of the stager's handshake (NC_HS_WATCH=0: off): events in a ring, printed by a watchdog when
    // a sync of the main thread has waited 5 s
    struct hs_ev {
        double   t;
        int      kind, a, b;
        uint32_t c;
    };
    static constexpr int k_hs_ring = 4096;
    void hs_note(int kind, int a, int b, uint32_t c) {
        if (!hs_watch_on_) return;
        const uint32_t i = hs_ev_n_.fetch_add(1, std::memory_order_relaxed);
        hs_ring_[i % k_hs_ring] = {hs_ms(), kind, a, b, c};
    }
    void wsync(int what) {
        hs_sync_what_.store(what, std::memory_order_relaxed);
        hs_sync_t0_.store(hs_watch_on_ ? hs_ms() : 0.0, std::memory_order_release);
        ops_->sync(L_);
        hs_sync_t0_.store(0.0, std::memory_order_release);
    }
    void hs_watchdog() {
        double dumped_for = -1.0;
        while (!hs_quit_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const double t0 = hs_sync_t0_.load(std::memory_order_acquire);
            if (t0 <= 0.0 || hs_ms() - t0 < 5000.0 || t0 == dumped_for) continue;
            dumped_for = t0;
            const uint32_t n = hs_ev_n_.load(std::memory_order_relaxed);
            std::fprintf(stderr, "[hs watch] sync %d waiting %.0f ms; tag_h %u, last job tag %u, late %u, busy %d, has_job %d\n",
                         hs_sync_what_.load(), hs_ms() - t0, *hs_tag_h_, hs_tag_, hs_late_h_ ? *hs_late_h_ : 0u,
                         (int) hs_busy_, (int) hs_has_job_);
            for (uint32_t il = 0; il < hp_.n_layer; ++il) {
                if (hp_.is_moe(il)) {
                    std::fprintf(stderr, " L%u r%u d%u", il, hs_flags_h_[2 * il], hs_done_h_[il]);
                }
            }
            std::fprintf(stderr, "\n");
            std::fprintf(stderr, "[hs watch] streams st %d cs %d ms %d hs_dm %d; events pend %d tbl %d ms_fork %d ms_done %d pf_route %d xpf %d\n",
                         kg::stream_state(st_), cs_ ? kg::stream_state(cs_) : 9, ms_ ? kg::stream_state(ms_) : 9,
                         hs_dm_ ? kg::stream_state(hs_dm_) : 9, pend_ev_ ? (int) kg::event_done(pend_ev_) : 9,
                         tbl_ev_ ? (int) kg::event_done(tbl_ev_) : 9, ms_fork_ ? (int) kg::event_done(ms_fork_) : 9,
                         ms_done_ ? (int) kg::event_done(ms_done_) : 9, pf_route_ev_ ? (int) kg::event_done(pf_route_ev_) : 9,
                         xpf_ev_ ? (int) kg::event_done(xpf_ev_) : 9);
            for (uint32_t i = n > 80 ? n - 80 : 0; i < n; ++i) {
                const hs_ev & e = hs_ring_[i % k_hs_ring];
                std::fprintf(stderr, "  %.1f k%d %d %d %u\n", e.t, e.kind, e.a, e.b, e.c);
            }
            std::fflush(stderr);
        }
    }
    void hs_stop() {
        if (hs_wd_.joinable()) {
            hs_quit_ = true;
            hs_wd_.join();
            hs_quit_ = false;
        }
        if (hs_thr_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(hs_mu_);
                hs_quit_ = true;
            }
            hs_cv_.notify_all();
            hs_thr_.join();
        }
    }
    // a step's job: the MoE layers that take the stager's path, in order, and whether each predicts the next one
    struct hs_job {
        uint32_t tag = 0;
        int      P = 0;
        std::vector<std::pair<int, bool>> layers;
    };
    // whether this step's MoE layer il goes through the stager (the same test at the job's making and in the layer)
    bool hs_layer(uint32_t il, int64_t T) const {
        return hs_on_ && hs_step_ && il < hp_.n_layer && can_overlap_moe(il, T);
    }
    bool hs_predicts(uint32_t il, int64_t T) const {
        const int nl = next_moe_.empty() || hs_pf_ <= 0 ? -1 : next_moe_[il];
        return nl >= 0 && hs_layer((uint32_t) nl, T) && dl_[(size_t) nl].gate_inp.type == q4::T_F32 &&
               dl_[(size_t) nl].gate_inp.data;
    }
    void hs_begin(int64_t T) {
        hs_step_ = hs_on_ && direct_ && T <= small_T_ && T <= dev_route_max_;
        if (!hs_step_) {
            return;
        }
        hs_wait();
        hs_job j;
        j.tag = ++hs_tag_;
        hs_note(1, (int) T, use_graph() ? 1 : 0, j.tag);
        *hs_tag_h_ = hs_tag_;
        ops_->copy(L_, hs_tag_d_, hs_tag_h_, 4);
        j.P = (int) (T * hp_.n_expert_used);
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            if (hp_.is_moe(il) && hs_layer(il, T)) {
                j.layers.push_back({(int) il, hs_predicts(il, T)});
            }
        }
        {
            std::lock_guard<std::mutex> lk(hs_mu_);
            hs_jobq_ = std::move(j);
            hs_has_job_ = true;
        }
        hs_cv_.notify_all();
    }
    // the main thread waits for the stager's last job (before it changes the residency the stager reads)
    static double hs_ms() {
        static const auto t0 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    void hs_wait() {
        if (!hs_on_) {
            return;
        }
        static const bool dbg = std::getenv("NC_HS_DEBUG") != nullptr;
        const double t0 = dbg ? hs_ms() : 0.0;
        std::unique_lock<std::mutex> lk(hs_mu_);
        hs_cv_.wait(lk, [&] { return !hs_has_job_ && !hs_busy_; });
        if (dbg && hs_ms() - t0 > 20.0) {
            std::fprintf(stderr, "[hs] %.1f hs_wait took %.1f ms\n", hs_ms(), hs_ms() - t0);
        }
    }
    bool hs_spin(uint32_t idx, uint32_t tag) {
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t n = 0;
        while (__atomic_load_n(&hs_flags_h_[idx], __ATOMIC_ACQUIRE) != tag) {
            if ((++n & 0xfffff) == 0) {
                if (hs_quit_) {
                    return false;
                }
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
                    std::fprintf(stderr, "nemochonk gpu backend: the stager waited 60 s for a layer's routing (flag %u = %u, tag %u)\n",
                                 idx, __atomic_load_n(&hs_flags_h_[idx], __ATOMIC_ACQUIRE), tag);
                    for (uint32_t il = 0; il < hp_.n_layer; ++il) {
                        if (hp_.is_moe(il)) {
                            std::fprintf(stderr, "  layer %u: routing %u, prediction %u, done %u\n", il,
                                         hs_flags_h_[2 * il], hs_flags_h_[2 * il + 1], hs_done_h_[il]);
                        }
                    }
                    return false;
                }
            }
        }
        return true;
    }
    void hs_loop() {
        const int64_t NE = hp_.n_expert, NU = hp_.n_expert_used;
        std::vector<int32_t> u;
        for (;;) {
            hs_job j;
            {
                std::unique_lock<std::mutex> lk(hs_mu_);
                hs_cv_.wait(lk, [&] { return hs_quit_ || hs_has_job_; });
                if (hs_quit_) {
                    return;
                }
                j = std::move(hs_jobq_);
                hs_has_job_ = false;
                hs_busy_ = true;
            }
            int used[2] = {0, 0};
            bool pre_valid_for = false;
            int pre_layer = -1;
            auto uniq = [&](const int32_t * sel) {
                u.clear();
                for (int i = 0; i < j.P; ++i) {
                    const int32_t e = sel[i];
                    if (e >= 0 && e < NE && std::find(u.begin(), u.end(), e) == u.end()) {
                        u.push_back(e);
                    }
                }
            };
            // a miss whose score beats the pads' evicted residents' (+ margin, as manage's own moves ask) is copied
            // into a landing pad: used from there this step, resident from the next (manage)
            auto land = [&](uint32_t il, int32_t e) -> uint8_t * {
                if (hs_pad_i_ >= hs_pads_.size()) {
                    return nullptr;
                }
                const size_t key = (size_t) il * NE + e;
                if (score_[key] + 1.0f <= hs_pad_sc_[hs_pad_i_] + margin_) {
                    return nullptr;
                }
                const int32_t sl = hs_pads_[hs_pad_i_++];
                uint8_t * dst = slot_ptr(sl);
                const dlayer & d = dl_[il];
                kg::copy_h2d(hs_dm_, dst, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
                kg::copy_h2d(hs_dm_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * down_bytes(il),
                             down_bytes(il));
                hs_landed_.push_back({sl, (int64_t) key});
                ++hs_copies_;
                ++hs_landn_;
                return dst;
            };
            auto stage_one = [&](uint32_t il, int32_t e, int r) -> uint8_t * {
                if (uint8_t * p = land(il, e)) {
                    return p;
                }
                uint8_t * dst = hs_region_[r] + (uint64_t) used[r]++ * slot_bytes_;
                const dlayer & d = dl_[il];
                kg::copy_h2d(hs_dm_, dst, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
                kg::copy_h2d(hs_dm_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * down_bytes(il),
                             down_bytes(il));
                ++hs_copies_;
                return dst;
            };
            for (size_t li = 0; li < j.layers.size(); ++li) {
                const uint32_t il = (uint32_t) j.layers[li].first;
                const int r = hs_ord_[il] & 1;
                auto & pre = hs_pre_[il];
                if (pre_layer != (int) il || !pre_valid_for) {
                    pre.clear();
                    used[r] = 0;
                }
                hs_note(4, (int) il, 0, j.tag);
                if (!hs_spin(2 * il, j.tag)) {
                    hs_note(10, (int) il, 0, j.tag);
                    break;
                }
                uniq(hs_sel_h_ + (size_t) (2 * il) * 8 * NU);
                uint32_t * pt = hs_patch_h_ + (size_t) il * hs_patch_stride_;
                uint32_t n = 0;
                auto put = [&](int32_t e, const uint8_t * up) {
                    uint32_t * q = pt + 1 + 5 * n++;
                    const uint64_t a = (uint64_t) (uintptr_t) up, b = a + max_up_bytes_;
                    q[0] = (uint32_t) e;
                    q[1] = (uint32_t) a;
                    q[2] = (uint32_t) (a >> 32);
                    q[3] = (uint32_t) b;
                    q[4] = (uint32_t) (b >> 32);
                };
                for (int32_t e : u) {
                    if (slot_of_[(size_t) il * NE + e] >= 0) {
                        continue;
                    }
                    ++hs_miss_;
                    const uint8_t * up = nullptr;
                    for (const auto & pe : pre) {
                        if (pe.first == e) {
                            up = pe.second;
                            break;
                        }
                    }
                    if (up) {
                        ++hs_pfhit_;
                    } else if (used[r] < hs_n_) {
                        up = stage_one(il, e, r);
                    } else {
                        up = land(il, e);
                    }
                    if (up) {
                        put(e, up);
                    }
                }
                __atomic_store_n(&pt[0], n, __ATOMIC_RELEASE);
                // the copies landed, then the flag from here (a value written by a stream could queue behind the
                // compute stream's wait for it, where streams share a hardware queue)
                kg::stream_sync(hs_dm_);
                __atomic_store_n(&hs_done_h_[il], j.tag, __ATOMIC_RELEASE);
                hs_note(2, (int) il, (int) n, j.tag);
                pre_valid_for = false;
                // the next MoE layer's predicted misses, into the other region
                if (j.layers[li].second && li + 1 < j.layers.size()) {
                    const uint32_t nl = (uint32_t) j.layers[li + 1].first;
                    const int nr = hs_ord_[nl] & 1;
                    auto & npre = hs_pre_[nl];
                    npre.clear();
                    used[nr] = 0;
                    if (!hs_spin(2 * nl + 1, j.tag)) {
                        break;
                    }
                    uniq(hs_sel_h_ + (size_t) (2 * nl + 1) * 8 * NU);
                    for (int32_t e : u) {
                        if (used[nr] >= hs_pf_) {
                            break;
                        }
                        if (slot_of_[(size_t) nl * NE + e] >= 0) {
                            continue;
                        }
                        npre.push_back({e, stage_one(nl, e, nr)});
                        ++hs_pfcopies_;
                    }
                    pre_layer = (int) nl;
                    pre_valid_for = true;
                }
            }
            hs_note(5, (int) j.layers.size(), 0, j.tag);
            {
                std::lock_guard<std::mutex> lk(hs_mu_);
                hs_busy_ = false;
            }
            hs_cv_.notify_all();
        }
    }

    bool can_overlap_moe(uint32_t il, int64_t T) const {
        return moe_overlap_ && direct_ && ms_ && stage_n_ > 0 && T <= dev_route_max_ && hp_.is_moe(il) &&
               kg::moe_type_ok(dl_[il].up_exps->type) && kg::moe_type_ok(dl_[il].down_exps->type);
    }

    // Parallel Mistral-5 shortcut branch for prefill (T > dev_route_max_):
    // Phase 1 launches router gate_inp + topk + ACE D2H copy + pf_route_ev_ + latent_down BEFORE gdp/mqa so
    // b_.shortcut stays hot in Infinity Cache and routing completes ~30ms ahead of CPU counting sort (zero GPU bubble).
    bool can_overlap_moe_prefill(uint32_t il, int64_t T) const {
        static const bool on = !std::getenv("NC_NO_PF_OV") || std::atoi(std::getenv("NC_NO_PF_OV")) == 0;
        return on && direct_ && !host_route_ && pf_route_ev_ && T > dev_route_max_ && hp_.has_ffn(il) && hp_.is_moe(il);
    }
    void moe_route_prefill_async(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, NE = hp_.n_expert, NU = hp_.n_expert_used, LD = hp_.n_latent;
        static const bool pdet = std::getenv("NC_PROF_DETAIL") && std::atoi(std::getenv("NC_PROF_DETAIL")) != 0;
        const bool ok_f32 = T > 8 && d.gate_inp.type == q4::T_F32 && d.gate_inp.data &&
                            kg::gemm_f32(st_, (const float *) d.gate_inp.data, d.gate_inp.n_in, d.gate_inp.n_out,
                                         b_.shortcut, (int) E, (int) T, b_.rlog, (int) NE);
        if (!ok_f32) {
            mm(d.gate_inp, b_.shortcut, E, T, b_.rlog, NE);
        }
        if (pdet && il == 3 && T > 8) {
            std::fprintf(stderr, "[DETAIL L3] ok_f32=%d w=%p x=%p n_in=%d n_out=%d type=%u\n",
                         (int) ok_f32, (const void *) d.gate_inp.data, (const void *) b_.shortcut,
                         d.gate_inp.n_in, d.gate_inp.n_out, d.gate_inp.type);
        }
        kg::route_topk(st_, b_.rlog, (int) T, (int) NE, (int) NU, sm.probs_b_dev, hp_.bias_on_logits,
                       hp_.expert_norm, hp_.expert_scale, b_.psel, b_.pwts);
        if (pf_on_ && hd_psel_ && hd_pwts_) {
            kg::copy_ace(st_, hd_psel_, b_.psel, 4ull * T * NU);
            kg::copy_ace(st_, hd_pwts_, b_.pwts, 4ull * T * NU);
        } else {
            ops_->copy(L_, h_.psel, b_.psel, 4ull * T * NU);
            ops_->copy(L_, h_.pwts, b_.pwts, 4ull * T * NU);
        }
        kg::event_record(st_, pf_route_ev_);
        mm(d.latent_down, b_.shortcut, E, T, b_.lat, LD);
        mark(ph_route);
    }
    // Phase 2 queues shared expert (up_sh + down_sh -> b_.y) immediately so GPU stays 100% busy while CPU finishes
    // counting sort from the already-completed pf_route_ev_, then executes routed experts + routed_norm + latent_up (+= b_.y).
    void moe_finish_prefill_async(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, LD = hp_.n_latent, F = hp_.n_ff_exp[il];
        const float rc = hp_.relu_clamp > 0.0f ? hp_.relu_clamp : -1.0f;
        mm_ex(d.up_sh, b_.cur, E, T, b_.ffu, F, rc, false);
        mm(d.down_sh, b_.ffu, F, T, b_.y, E);
        mark(ph_shared);
        moe_host(il, T, true);
        kg::hc_read(st_, b_.routed, (int) T, 1, (int) LD, ones_, sm.routed_norm, hp_.rms_eps, b_.routed);
        mm_ex(d.latent_up, b_.routed, LD, T, b_.y, E, 0.0f, true);
        mark(ph_shared);
    }

    // Parallel Mistral-5 shortcut branch (phase 1): routes b_.shortcut and launches PCIe expert staging on ms_ BEFORE
    // gdp/mqa + shared expert run on st_, hiding PCIe misses behind VRAM compute (100% HIP-graph captured).
    void moe_stage_async(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, NE = hp_.n_expert, NU = hp_.n_expert_used, LD = hp_.n_latent;
        x8_shared(b_.shortcut);
        bool moe_packed = false;
        if (T <= 8 && d.gate_inp.type == q4::T_Q8_0 && d.latent_down.type == q4::T_Q8_0 &&
            d.gate_inp.data && d.latent_down.data) {
            kg::q8_pack_desc pk{};
            pk.n_mats = 2;
            pk.n_in = (int) E;
            pk.rb = d.gate_inp.row_bytes;
            pk.w[0] = d.gate_inp.data;    pk.y[0] = b_.rlog; pk.n_out[0] = d.gate_inp.n_out;    pk.ldy[0] = (int) NE;
            pk.w[1] = d.latent_down.data; pk.y[1] = b_.lat;  pk.n_out[1] = d.latent_down.n_out; pk.ldy[1] = (int) LD;
            pk.row_off[0] = 0;
            pk.row_off[1] = pk.n_out[0];
            pk.row_off[2] = pk.n_out[0] + pk.n_out[1];
            moe_packed = kg::gemv_q8_pack(st_, pk, b_.shortcut, (int) E, (int) T, T == 1 ? b_.x8 : x8n_);
        }
        if (!moe_packed) {
            mm(d.gate_inp, b_.shortcut, E, T, b_.rlog, NE);
            mm(d.latent_down, b_.shortcut, E, T, b_.lat, LD);
        }
        x8_shared(nullptr);
        kg::route_topk(st_, b_.rlog, (int) T, (int) NE, (int) NU, sm.probs_b_dev, hp_.bias_on_logits,
                       hp_.expert_norm, hp_.expert_scale, b_.dsel, b_.dwts);
        mark(ph_route);
        if (hs_layer(il, T)) {
            // the stager's path: this layer's routing to the host, then the next MoE layer's predicted routing
            kg::publish_sel(st_, b_.dsel, (int) (T * NU), hs_sel_d_ + (size_t) (2 * il) * 8 * NU, hs_flags_d_ + 2 * il,
                            hs_tag_d_);
            if (hs_predicts(il, T)) {
                const int nl = next_moe_[il];
                const dsmall & nsm = sm_[(size_t) nl];
                kg::hc_read(st_, b_.S, (int) T, (int) hp_.hc, (int) E, nsm.hc_moe_read, nsm.pre_exp_norm, hp_.rms_eps,
                            xpf_x_[0]);
                kg::router_f32(st_, (const float *) dl_[(size_t) nl].gate_inp.data, (int) E, (int) NE, xpf_x_[0],
                               (int) T, xpf_rlog_, (int) NE);
                kg::route_topk(st_, xpf_rlog_, (int) T, (int) NE, (int) NU, nsm.probs_b_dev, hp_.bias_on_logits,
                               hp_.expert_norm, hp_.expert_scale, hs_psel_, hs_pwts_);
                kg::publish_sel(st_, hs_psel_, (int) (T * NU), hs_sel_d_ + (size_t) (2 * nl + 1) * 8 * NU,
                                hs_flags_d_ + 2 * nl + 1, hs_tag_d_);
            }
            return;
        }
        const uint8_t * const * tab = b_.etab + (size_t) il * 2 * NE;
        // a prefetch of this layer's experts (issued at the last MoE layer): its table, the staged ones in VRAM
        for (int k = 0; k < 2; ++k) {
            if (xpf_for_[k] == (int) il) {
                tab = xpf_tab_[k];
                xpf_for_[k] = -1;
            }
        }
        const auto & hr = hrange_[il];
        // the next MoE layer's input predicted from the streams now (on the compute stream: a small read, and the
        // staging stream may still be busy with the last prefetch)
        const int nl = xpf_on_ && !hs_on_ && il < hp_.n_layer ? next_moe_[il] : -1;
        const bool xpf = nl >= 0 && can_overlap_moe((uint32_t) nl, T) && dl_[(size_t) nl].gate_inp.type == q4::T_F32 &&
                         dl_[(size_t) nl].gate_inp.data;
        if (xpf) {
            const dsmall & nsm = sm_[(size_t) nl];
            kg::hc_read(st_, b_.S, (int) T, (int) hp_.hc, (int) E, nsm.hc_moe_read, nsm.pre_exp_norm, hp_.rms_eps,
                        xpf_x_[xpf_buf_]);
        }
        kg::event_record(st_, ms_fork_);
        kg::stream_wait(ms_, ms_fork_);
        if (!pend_.empty()) {
            // Avoid concurrent SDMA (cs_) + compute PCIe reads (ms_) on hipHostRegister'd MAP_PRIVATE pages.
            kg::stream_wait(ms_, pend_ev_);
        }
        kg::stage_misses(ms_, tab, stage_tab_, b_.dsel, (int) (T * NU), (int) NE, hr.first, hr.second, stage_,
                         slot_bytes_, max_up_bytes_, up_bytes(il), down_bytes(il), stage_n_);
        kg::event_record(ms_, ms_done_);
        if (xpf) {
            // after this layer's own misses: the predicted ones of the next MoE layer, while this one computes
            const dlayer & nd = dl_[(size_t) nl];
            const int k = xpf_buf_;
            xpf_buf_ ^= 1;
            kg::router_f32(ms_, (const float *) nd.gate_inp.data, (int) E, (int) NE, xpf_x_[k], (int) T, xpf_rlog_,
                           (int) NE);
            kg::route_topk(ms_, xpf_rlog_, (int) T, (int) NE, (int) NU, sm_[(size_t) nl].probs_b_dev,
                           hp_.bias_on_logits, hp_.expert_norm, hp_.expert_scale, xpf_sel_[k], xpf_wts_);
            const auto & nhr = hrange_[(size_t) nl];
            kg::stage_misses(ms_, b_.etab + (size_t) nl * 2 * NE, xpf_tab_[k], xpf_sel_[k], (int) (T * NU), (int) NE,
                             nhr.first, nhr.second, xpf_stage_[k], slot_bytes_, max_up_bytes_, up_bytes((uint32_t) nl),
                             down_bytes((uint32_t) nl), xpf_n_);
            xpf_for_[k] = nl;
            if (xpf_stats_) {
                kg::copy_ace(ms_, hd_xpf_ + 4ull * (size_t) nl * 8 * NU, xpf_sel_[k], 4ull * T * NU);
            }
        }
    }

    // Parallel Mistral-5 shortcut branch (phase 2): runs shared expert (VRAM) while ms_ finishes PCIe staging,
    // then joins ms_ and runs moe_up/moe_down/routed_norm/latent_up (+= b_.y).
    void moe_finish_async(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, NE = hp_.n_expert, NU = hp_.n_expert_used, LD = hp_.n_latent;
        const int64_t F = hp_.n_ff_exp[il];
        const float rc = hp_.relu_clamp > 0.0f ? hp_.relu_clamp : -1.0f;
        mm_ex(d.up_sh, b_.cur, E, T, b_.ffu, F, rc, false);
        mm(d.down_sh, b_.ffu, F, T, b_.y, E);
        mark(ph_shared);
        if (hs_layer(il, T)) {
            kg::wait_flag(st_, hs_done_d_ + il, hs_tag_d_, hs_ok_d_ + il, hs_late_d_, hs_timeout_ms_);
            kg::apply_patch(st_, b_.etab + (size_t) il * 2 * NE, stage_tab_, (int) NE,
                            hs_patch_d_ + (size_t) il * hs_patch_stride_, hs_ok_d_ + il);
        } else {
            kg::stream_wait(st_, ms_done_);
        }
        const uint8_t * const * tab = stage_tab_;
        kg::moe_up(st_, d.up_exps->type, tab, q4::row_bytes(d.up_exps->type, LD), (int) LD, (int) F, b_.lat,
                   (int) LD, b_.dsel, (int) T, (int) NU, hp_.relu_clamp, b_.eu, b_.codes);
        mark(ph_eup);
        const uint64_t drb = q4::row_bytes(d.down_exps->type, F);
        if (fast_down_ && kg::moe_down_fast_ok(d.down_exps->type, drb)) {
            kg::moe_down_fast(st_, d.down_exps->type, tab + NE, drb, (int) F, (int) LD, b_.eu, b_.dsel, b_.dwts,
                              (int) T, (int) NU, b_.routed, b_.codes, prec_);
        } else {
            kg::moe_down(st_, d.down_exps->type, tab + NE, drb, (int) F, (int) LD, b_.eu, b_.dsel, b_.dwts,
                         (int) T, (int) NU, b_.routed, b_.codes);
        }
        ops_->copy(L_, h_.selring + (size_t) il * 8 * NU, b_.dsel, 4ull * T * NU);
        sel_n_[il] = (int32_t) T;
        dev_steps_ = T;
        mark(ph_experts);
        kg::hc_read(st_, b_.routed, (int) T, 1, (int) LD, ones_, sm.routed_norm, hp_.rms_eps, b_.routed);
        mm_ex(d.latent_up, b_.routed, LD, T, b_.y, E, 0.0f, true);
        mark(ph_shared);
    }

    void moe(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, NE = hp_.n_expert, NU = hp_.n_expert_used, LD = hp_.n_latent;
        const int64_t F = hp_.n_ff_exp[il];
        x8_shared(b_.shortcut);
        bool moe_packed = false;
        if (T <= 8 && d.gate_inp.type == q4::T_Q8_0 && d.latent_down.type == q4::T_Q8_0 &&
            d.gate_inp.data && d.latent_down.data) {
            kg::q8_pack_desc pk{};
            pk.n_mats = 2;
            pk.n_in = (int) E;
            pk.rb = d.gate_inp.row_bytes;
            pk.w[0] = d.gate_inp.data;    pk.y[0] = b_.rlog; pk.n_out[0] = d.gate_inp.n_out;    pk.ldy[0] = (int) NE;
            pk.w[1] = d.latent_down.data; pk.y[1] = b_.lat;  pk.n_out[1] = d.latent_down.n_out; pk.ldy[1] = (int) LD;
            pk.row_off[0] = 0;
            pk.row_off[1] = pk.n_out[0];
            pk.row_off[2] = pk.n_out[0] + pk.n_out[1];
            moe_packed = kg::gemv_q8_pack(st_, pk, b_.shortcut, (int) E, (int) T, T == 1 ? b_.x8 : x8n_);
        }
        if (!moe_packed) {
            mm(d.gate_inp, b_.shortcut, E, T, b_.rlog, NE);
            mm(d.latent_down, b_.shortcut, E, T, b_.lat, LD);
        }
        x8_shared(nullptr);
        if (direct_ && T <= dev_route_max_ && kg::moe_type_ok(d.up_exps->type) && kg::moe_type_ok(d.down_exps->type)) {
            // decode: the routing, the experts and their weighted sum on the device, the experts' rows from the table
            // (VRAM or the bus); the choice goes back to the host after the step (manage)
            kg::route_topk(st_, b_.rlog, (int) T, (int) NE, (int) NU, sm.probs_b_dev, hp_.bias_on_logits,
                           hp_.expert_norm, hp_.expert_scale, b_.dsel, b_.dwts);
            mark(ph_route);
            const uint8_t * const * tab = b_.etab + (size_t) il * 2 * NE;
            if (stage_n_ > 0) {
                if (!pend_.empty()) {
                    kg::stream_wait(st_, pend_ev_);
                }
                // the step's missed experts into VRAM first (wide reads of the bus), the kernels then read them there
                const auto & hr = hrange_[il];
                kg::stage_misses(st_, tab, stage_tab_, b_.dsel, (int) (T * NU), (int) NE, hr.first, hr.second, stage_,
                                 slot_bytes_, max_up_bytes_, up_bytes(il), down_bytes(il), stage_n_);
                tab = stage_tab_;
            }
            kg::moe_up(st_, d.up_exps->type, tab, q4::row_bytes(d.up_exps->type, LD), (int) LD, (int) F, b_.lat,
                       (int) LD, b_.dsel, (int) T, (int) NU, hp_.relu_clamp, b_.eu, b_.codes);
            mark(ph_eup);
            const uint64_t drb = q4::row_bytes(d.down_exps->type, F);
            if (fast_down_ && kg::moe_down_fast_ok(d.down_exps->type, drb)) {
                kg::moe_down_fast(st_, d.down_exps->type, tab + NE, drb, (int) F, (int) LD, b_.eu, b_.dsel, b_.dwts,
                                  (int) T, (int) NU, b_.routed, b_.codes, prec_);
            } else {
                kg::moe_down(st_, d.down_exps->type, tab + NE, drb, (int) F, (int) LD, b_.eu, b_.dsel, b_.dwts,
                             (int) T, (int) NU, b_.routed, b_.codes);
            }
            ops_->copy(L_, h_.selring + (size_t) il * 8 * NU, b_.dsel, 4ull * T * NU);
            sel_n_[il] = (int32_t) T;
            dev_steps_ = T;
            mark(ph_experts);
        } else {
            moe_host(il, T);
        }
        kg::hc_read(st_, b_.routed, (int) T, 1, (int) LD, ones_, sm.routed_norm, hp_.rms_eps, b_.routed);
        // the shared expert on the FFN read, plus the routed part's latent_up (fused relu2 and residual add)
        const float rc = hp_.relu_clamp > 0.0f ? hp_.relu_clamp : -1.0f;
        mm_ex(d.up_sh, b_.cur, E, T, b_.ffu, F, rc, false);
        mm(d.down_sh, b_.ffu, F, T, b_.y, E);
        mm_ex(d.latent_up, b_.routed, LD, T, b_.y, E, 0.0f, true);
        mark(ph_shared);
    }

    // a prompt step's routed experts: device top-k + flat O(N) counting sort on host, experts grouped by expert
    void moe_host(uint32_t il, int64_t T, bool pre_routed = false) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t NE = hp_.n_expert, NU = hp_.n_expert_used, LD = hp_.n_latent;
        const int64_t F = hp_.n_ff_exp[il];
        const int buf = pre_routed ? (int) (il & 1u) : 0;
        const int64_t idx_off = (int64_t) buf * idx_stride_;
        if (pre_routed && pf_idx_armed_[buf]) {
            kg::event_sync(pf_idx_ev_[buf]);
        }
        int32_t * rows = h_.idx + idx_off;
        int32_t * pos = rows + T * NU;
        float * wts = (float *) (rows + 2 * T * NU);
        sort_runs_.clear();
        sort_runs_.reserve((size_t) NE);
        auto & runs = sort_runs_;
        sort_cnt_.assign((size_t) NE, 0);
        auto & cnt = sort_cnt_;
        int32_t n = 0;
        if (!host_route_) {
            // each input's NU experts and weights on the device (ascending expert order); flat 2-pass counting sort
            if (pre_routed) {
                kg::event_sync(pf_route_ev_);
            } else {
                kg::route_topk(st_, b_.rlog, (int) T, (int) NE, (int) NU, sm.probs_b_dev, hp_.bias_on_logits,
                               hp_.expert_norm, hp_.expert_scale, b_.psel, b_.pwts);
                if (pf_on_ && hd_psel_ && hd_pwts_) {
                    kg::copy_ace(st_, hd_psel_, b_.psel, 4ull * T * NU);
                    kg::copy_ace(st_, hd_pwts_, b_.pwts, 4ull * T * NU);
                } else {
                    ops_->copy(L_, h_.psel, b_.psel, 4ull * T * NU);
                    ops_->copy(L_, h_.pwts, b_.pwts, 4ull * T * NU);
                }
                ops_->sync(L_);
            }
            const int64_t Ntot = T * NU;
            const int32_t * ps = h_.psel;
            const float * pw = h_.pwts;
            for (int64_t idx = 0; idx < Ntot; ++idx) {
                ++cnt[(size_t) ps[idx]];
            }
            sort_cur_.resize((size_t) NE);
            auto & cur = sort_cur_;
            for (int64_t e = 0; e < NE; ++e) {
                if (cnt[(size_t) e] > 0) {
                    runs.push_back({(int32_t) e, n});
                    cur[(size_t) e] = n;
                    n += cnt[(size_t) e];
                }
            }
            for (int64_t t = 0; t < T; ++t) {
                const int64_t base = t * NU;
                for (int64_t k = 0; k < NU; ++k) {
                    const int32_t e = ps[base + k];
                    const int32_t dst = cur[(size_t) e]++;
                    rows[dst] = (int32_t) t;
                    pos[base + k] = dst;
                    wts[base + k] = pw[base + k];
                }
            }
        } else {
            ops_->copy(L_, h_.rlog, b_.rlog, 4ull * T * NE);
            ops_->sync(L_);
            std::vector<std::vector<std::pair<int32_t, float>>> by_e((size_t) NE);
            vecf p((size_t) NE), sel((size_t) NE);
            std::vector<int32_t> ord((size_t) NE);
            for (int64_t t = 0; t < T; ++t) {
                const float * lg = h_.rlog + t * NE;
                for (int64_t e = 0; e < NE; ++e) {
                    p[e] = sigmoid(lg[e]);
                    sel[e] = (hp_.bias_on_logits ? lg[e] : p[e]) + sm.probs_b[e];
                }
                std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + NU, ord.end(),
                                  [&](int32_t a, int32_t b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
                float wsum = 0.0f;
                for (int64_t i = 0; i < NU; ++i) {
                    wsum += p[ord[i]];
                }
                wsum = std::max(wsum, 6.103515625e-5f);
                for (int64_t i = 0; i < NU; ++i) {
                    const int32_t e = ord[i];
                    float w = p[e];
                    if (hp_.expert_norm) {
                        w /= wsum;
                    }
                    by_e[(size_t) e].push_back({(int32_t) t, w * hp_.expert_scale});
                }
            }
            std::vector<int32_t> fill((size_t) T, 0);
            for (int64_t e = 0; e < NE; ++e) {
                cnt[(size_t) e] = (int32_t) by_e[(size_t) e].size();
                if (by_e[(size_t) e].empty()) {
                    continue;
                }
                runs.push_back({(int32_t) e, n});
                for (const auto & u : by_e[(size_t) e]) {
                    rows[n] = u.first;
                    const int32_t k = fill[(size_t) u.first]++;
                    pos[u.first * NU + k] = n;
                    wts[u.first * NU + k] = u.second;
                    ++n;
                }
            }
        }
        const uint64_t pf_sbytes = 4ull * (uint64_t) k_head_rows * (uint64_t) hp_.n_vocab;
        const uint64_t lat_xq_bytes = (((uint64_t) T * (uint64_t) LD + 63ull) & ~63ull);
        const uint64_t lat_need = lat_xq_bytes + (uint64_t) T * (uint64_t) (LD / 32) * 4ull;
        const uint64_t eu_bytes = 4ull * (uint64_t) std::max<int64_t>(b_.eu_rows, 8 * NU) * (uint64_t) F;
        const bool mxfp4_pf = grouped_ && d.up_exps->type == q4::T_MXFP4 && d.down_exps->type == q4::T_MXFP4 &&
                              b_.logits != nullptr && (LD % 32 == 0) && (F % 32 == 0) && lat_need <= pf_sbytes &&
                              (!std::getenv("NC_PREFILL_CANON") || std::atoi(std::getenv("NC_PREFILL_CANON")) == 0);
        if (pf_on_ && hd_idx_) {
            const uint8_t * hdi = hd_idx_ + 4ull * (uint64_t) idx_off;
            kg::copy_ace(st_, b_.rows, hdi, 4ull * T * NU);
            kg::copy_ace(st_, b_.pos, hdi + 4ull * T * NU, 4ull * T * NU);
            kg::copy_ace(st_, b_.wts, hdi + 8ull * T * NU, 4ull * T * NU);
        } else {
            ops_->copy(L_, b_.rows, rows, 4ull * T * NU);
            ops_->copy(L_, b_.pos, pos, 4ull * T * NU);
            ops_->copy(L_, b_.wts, wts, 4ull * T * NU);
        }
        if (pre_routed) {
            kg::event_record(st_, pf_idx_ev_[buf]);
            pf_idx_armed_[buf] = true;
        }
        if (mxfp4_pf) {
            // Zero-gather MoE UP: quantize b_.lat ONCE (3.5 MiB hot in Infinity Cache) and index directly via b_.rows.
            x8_x_ = nullptr;
            kg::quant_q8_rows(st_, b_.lat, (int) T, (int) LD, b_.logits, pf_sbytes);
        } else {
            kg::gather_rows(st_, b_.lat, b_.rows, n, (int) LD, b_.gath);
        }
        static const bool pdet = std::getenv("NC_PROF_DETAIL") && std::atoi(std::getenv("NC_PROF_DETAIL")) != 0;
        mark(pdet ? ph_eup : ph_route);
        // the cache: this layer's experts get this tick; the uploads queue on the compute stream before the products
        const uint64_t tick = ++tick_;
        int ring_used = 0;
        const size_t tab0 = (size_t) il * 2 * NE;
        const uint64_t max_dn = slot_bytes_ - max_up_bytes_;
        std::vector<const uint8_t *> upp(runs.size()), dnp(runs.size());
        int64_t n_stream = 0;
        for (size_t i = 0; i < runs.size(); ++i) {
            const int32_t e = runs[i].first;
            if (direct_) {
                // resident: its slot; else a DMA copy into the stream area for this step. manage() moves experts
                // into the cache after the step
                // Normalize prompt-step score weight so a long prefill ranks hot experts without locking out decode.
                const float pw = T > 8 ? (1.0f / std::max(1.0f, (float) T / 32.0f)) : 1.0f;
                note_use(il, e, cnt[(size_t) e], pw);
                if (slot_of_[(size_t) il * NE + e] >= 0) {
                    upp[i] = htab_[tab0 + e];
                    dnp[i] = htab_[tab0 + NE + e];
                } else if (pf_on_) {
                    // copied ahead on the copy stream (pf_pump): waited for below
                    const int32_t sl = pf_slot_[(size_t) il * NE + e];
                    if (sl < 0) {
                        throw error(strf("layer %u expert %d: not copied ahead", il, e));
                    }
                    upp[i] = stream_up_ + (uint64_t) sl * max_up_bytes_;
                    dnp[i] = stream_dn_ + (uint64_t) sl * max_dn;
                } else {
                    const int64_t sl = n_stream++;
                    uint8_t * dst_u = stream_up_ + (uint64_t) sl * max_up_bytes_;
                    uint8_t * dst_d = stream_dn_ + (uint64_t) sl * max_dn;
                    kg::copy_h2d(st_, dst_u, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
                    kg::copy_h2d(st_, dst_d, d.down_exps->data + (uint64_t) e * down_bytes(il), down_bytes(il));
                    upp[i] = dst_u;
                    dnp[i] = dst_d;
                }
                h_.etab[tab0 + e] = upp[i];
                h_.etab[tab0 + NE + e] = dnp[i];
            } else {
                const int32_t sl = expert_slot(il, e, tick, ring_used);
                upp[i] = slots_ + (uint64_t) sl * slot_bytes_;
                dnp[i] = upp[i] + max_up_bytes_;
                h_.etab[tab0 + e] = upp[i];
                h_.etab[tab0 + NE + e] = dnp[i];
            }
        }
        // the step's table (the grouped launch reads it): its own, so the managed one stays as it is
        if (pf_on_ && hd_etab_) {
            kg::copy_ace(st_, b_.ptab + tab0, hd_etab_ + 8ull * tab0, 8ull * 2 * NE);
        } else {
            ops_->copy(L_, b_.ptab + tab0, h_.etab + tab0, 8ull * 2 * NE);
        }
        if (pf_on_) {
            pf_pump(il);  // (every copy of this layer queued, its ready event recorded)
            kg::stream_wait(st_, pf_ready_[il]);
        }
        mark(ph_upload);
        // the experts in groups whose gathered rows fit the intermediate buffer (eu_rows_ rows): every expert's
        // weights are read once a step whatever the step's length
        const size_t tl0 = (size_t) il * 3 * (k_chunk * NU + NE);
        const size_t dtl0 = (size_t) il * (size_t) b_.tiles_stride;
        int32_t * tl = h_.tiles + tl0;
        int32_t n_tiles_all = 0;
        const int32_t max_gn = mxfp4_pf
                                   ? (int32_t) ((eu_bytes > 256ull ? (eu_bytes - 256ull) : 0ull) /
                                                ((uint64_t) F + (uint64_t) (F / 32) * 4ull))
                                   : b_.eu_rows;
        auto run_end = [&](size_t i) { return i + 1 < runs.size() ? runs[i + 1].second : n; };
        for (size_t ia = 0; ia < runs.size();) {
            const int32_t g0 = runs[ia].second;
            size_t ib = ia + 1;
            while (ib < runs.size() && run_end(ib) - g0 <= max_gn) {
                ++ib;
            }
            const int32_t gn = run_end(ib - 1) - g0;
            if (mxfp4_pf) {
                // Fast RDNA 2 tiled 128x64 + 128x32 v_perm_b32 + sdot4 grouped MXFP4 prefill GEMM:
                // zero-gather UP (indexed directly into quantized b_.lat) with fused relu_clamp^2 -> int8 (uq, ud)
                // directly into b_.eu, consumed immediately by DOWN from Infinity Cache (zero FP32 eu traffic).
                // Split full/large chunks (w > 32) onto 128x64 and tails/small experts (w <= 32) onto 128x32!
                int32_t * gt64 = tl + 3 * n_tiles_all;
                int32_t n64 = 0, n32 = 0;
                for (size_t i = ia; i < ib; ++i) {
                    const int32_t rn = run_end(i) - runs[i].second;
                    for (int32_t c = 0; c < rn; c += 64) {
                        if (std::min(64, rn - c) > 32) ++n64;
                        else                           ++n32;
                    }
                }
                int32_t * gt32 = gt64 + 3 * n64;
                int32_t i64 = 0, i32 = 0;
                for (size_t i = ia; i < ib; ++i) {
                    const int32_t e = runs[i].first, r0 = runs[i].second - g0;
                    const int32_t rn = run_end(i) - runs[i].second;
                    for (int32_t c = 0; c < rn; c += 64) {
                        const int32_t w = std::min(64, rn - c);
                        if (w > 32) {
                            gt64[3 * i64] = e; gt64[3 * i64 + 1] = r0 + c; gt64[3 * i64 + 2] = w;
                            ++i64;
                        } else {
                            gt32[3 * i32] = e; gt32[3 * i32 + 1] = r0 + c; gt32[3 * i32 + 2] = w;
                            ++i32;
                        }
                    }
                }
                const int32_t n_tiles = n64 + n32;
                int32_t * dt64 = b_.tiles + dtl0 + 3 * n_tiles_all;
                int32_t * dt32 = dt64 + 3 * n64;
                if (pf_on_ && hd_tiles_) {
                    kg::copy_ace(st_, dt64, hd_tiles_ + 4ull * (tl0 + 3 * (size_t) n_tiles_all), 4ull * 3 * n_tiles);
                } else {
                    ops_->copy(L_, dt64, gt64, 4ull * 3 * n_tiles);
                }
                n_tiles_all += n_tiles;
                const float rc = hp_.relu_clamp > 0.0f ? hp_.relu_clamp : -1.0f;
                const uint64_t eu_xq_bytes = (((uint64_t) gn * (uint64_t) F + 63ull) & ~63ull);
                if (n64 > 0) {
                    kg::gemm_mxfp4_grouped_q8(st_, b_.ptab + tab0, q4::row_bytes(d.up_exps->type, LD), (int) LD,
                                              (int) F, b_.logits, lat_xq_bytes, b_.rows + g0, dt64, n64, nullptr,
                                              (int) F, b_.eu, eu_bytes, gn, rc, 64);
                }
                if (n32 > 0) {
                    kg::gemm_mxfp4_grouped_q8(st_, b_.ptab + tab0, q4::row_bytes(d.up_exps->type, LD), (int) LD,
                                              (int) F, b_.logits, lat_xq_bytes, b_.rows + g0, dt32, n32, nullptr,
                                              (int) F, b_.eu, eu_bytes, gn, rc, 32);
                }
                if (n64 > 0) {
                    kg::gemm_mxfp4_grouped_q8(st_, b_.ptab + tab0 + NE, q4::row_bytes(d.down_exps->type, F), (int) F,
                                              (int) LD, b_.eu, eu_xq_bytes, nullptr, dt64, n64,
                                              b_.eo + (int64_t) g0 * LD, (int) LD, nullptr, 0, gn, 0.0f, 64);
                }
                if (n32 > 0) {
                    kg::gemm_mxfp4_grouped_q8(st_, b_.ptab + tab0 + NE, q4::row_bytes(d.down_exps->type, F), (int) F,
                                              (int) LD, b_.eu, eu_xq_bytes, nullptr, dt32, n32,
                                              b_.eo + (int64_t) g0 * LD, (int) LD, nullptr, 0, gn, 0.0f, 32);
                }
            } else if (grouped_) {
                // one launch a pass: tiles of at most 64 gathered rows of one expert, the expert's rows from the table
                int32_t * gt = tl + 3 * n_tiles_all;
                int32_t n_tiles = 0;
                for (size_t i = ia; i < ib; ++i) {
                    const int32_t e = runs[i].first, r0 = runs[i].second - g0;
                    const int32_t rn = run_end(i) - runs[i].second;
                    for (int32_t c = 0; c < rn; c += 64) {
                        gt[3 * n_tiles] = e;
                        gt[3 * n_tiles + 1] = r0 + c;
                        gt[3 * n_tiles + 2] = std::min(64, rn - c);
                        ++n_tiles;
                    }
                }
                int32_t * dt = b_.tiles + dtl0 + 3 * n_tiles_all;
                n_tiles_all += n_tiles;
                ops_->copy(L_, dt, gt, 4ull * 3 * n_tiles);
                q4a_mm a;
                a.w = slot_w(0, d.up_exps, 0);
                a.w.data = nullptr;
                a.w.experts = b_.ptab + tab0;
                a.x = b_.gath + (int64_t) g0 * LD;
                a.ldx = (int32_t) LD;
                a.y = b_.eu;
                a.ldy = (int32_t) F;
                a.T = gn;
                a.cols = b_.ident;
                a.tiles = dt;
                a.n_tiles = n_tiles;
                ops_->mm(L_, a);
                kg::relu2(st_, b_.eu, (int64_t) gn * F, hp_.relu_clamp);
                a.w = slot_w(0, d.down_exps, 0);
                a.w.data = nullptr;
                a.w.experts = b_.ptab + tab0 + NE;
                a.x = b_.eu;
                a.ldx = (int32_t) F;
                a.y = b_.eo + (int64_t) g0 * LD;
                a.ldy = (int32_t) LD;
                ops_->mm(L_, a);
            } else {
                for (size_t i = ia; i < ib; ++i) {
                    const int32_t r0 = runs[i].second;
                    mm(rows_w(upp[i], d.up_exps), b_.gath + (int64_t) r0 * LD, LD, run_end(i) - r0,
                       b_.eu + (int64_t) (r0 - g0) * F, F);
                }
                kg::relu2(st_, b_.eu, (int64_t) gn * F, hp_.relu_clamp);
                for (size_t i = ia; i < ib; ++i) {
                    const int32_t r0 = runs[i].second;
                    mm(rows_w(dnp[i], d.down_exps), b_.eu + (int64_t) (r0 - g0) * F, F, run_end(i) - r0,
                       b_.eo + (int64_t) r0 * LD, LD);
                }
            }
            ia = ib;
        }
        kg::combine_rows(st_, b_.eo, b_.pos, b_.wts, (int) T, (int) NU, (int) LD, b_.routed);
        if (pf_on_) {
            // the layer's copied experts are read: their ring slots may take the next layers' copies
            kg::event_record(st_, pf_done_[il]);
            pf_done_step_[il] = step_;
            pf_pump(-1);
        }
        mark(ph_experts);
        (void) sm;
        // the staging ring is reused by the next layer: its copies must be done before the host refills it
        if (ring_used > 0) {
            ops_->sync(L_);
        }
    }

    void forward(dev_seq & s, const int32_t * tok, int64_t T, int logits, vecf & lg) {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        const int64_t n0 = s.n;
        const gguf_tensor * emb = m_.tok_embd();
        const uint64_t erb = q4::row_bytes(emb->type, E);
        static const bool pdet = std::getenv("NC_PROF_DETAIL") && std::atoi(std::getenv("NC_PROF_DETAIL")) != 0;
        auto clk = []() { return std::chrono::steady_clock::now(); };
        auto dms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        auto ft0 = clk();
        ops_->sync(L_);  // the pinned embedding rows may still be read by the last call's copy
        reclaim(s.kvset, s.n + T);
        static const bool slot_check = std::getenv("NC_SLOT_CHECK") && std::atoi(std::getenv("NC_SLOT_CHECK")) != 0;
        if (slot_check && step_ % std::atoi(std::getenv("NC_SLOT_CHECK")) == 0) {
            dbg_slot_check(s, T);
        }
        // the step's buffers: a decode step's own, a prompt step's in the arena (its experts out first)
        if (direct_ && T <= small_T_) {
            if (arena_busy_ && n_arena_ > 0) {
                arena_busy_ = false;  // (manage() hands its slots out again)
                arena_T_ = 0;
            }
            b_ = b_small_;
        } else {
            arena_claim(T);
            b_ = b_big_;
        }
        auto ft1 = clk();
        ++step_;
        pf_start(T);
        auto ft2 = clk();
        dev_steps_ = 0;
        if (T >= 512) {
            constexpr int NT = 8;
            std::thread th[NT - 1];
            for (int ti = 1; ti < NT; ++ti) {
                const int64_t a = T * ti / NT, b = T * (ti + 1) / NT;
                th[ti - 1] = std::thread([=]() {
                    for (int64_t t = a; t < b; ++t) {
                        q4::dequantize_row(emb->type, emb->data + (uint64_t) tok[t] * erb, h_.emb + t * E, E);
                    }
                });
            }
            const int64_t b0 = T / NT;
            for (int64_t t = 0; t < b0; ++t) {
                q4::dequantize_row(emb->type, emb->data + (uint64_t) tok[t] * erb, h_.emb + t * E, E);
            }
            for (int ti = 0; ti < NT - 1; ++ti) {
                th[ti].join();
            }
        } else {
            for (int64_t t = 0; t < T; ++t) {
                q4::dequantize_row(emb->type, emb->data + (uint64_t) tok[t] * erb, h_.emb + t * E, E);
            }
        }
        auto ft3 = clk();
        hs_note(8, (int) T, (int) s.n, 0);
        hs_begin(T);
        if (std::getenv("NC_HS_DEBUG")) {
            std::fprintf(stderr, "[hs] %.1f fwd T=%lld logits=%d n=%lld graph=%d step=%d tag=%u\n", hs_ms(), (long long) T, logits,
                         (long long) s.n, (int) (T >= 1 && T <= 4 && logits && s.n > 0 && use_graph()), (int) hs_step_, hs_tag_);
        }
        if (T >= 1 && T <= 4 && logits && s.n > 0 && use_graph()) {
            decode_graph(s, T, logits, lg);
            return;
        }
        struct mtp_after {  // the MTP block over the step's pairs, after the trunk and its head, before manage()
            gpu_backend * b;
            dev_seq &     s;
            int64_t       n0, T;
            bool          done = false;
            void          run() {
                if (!done && b->mtp_on_) {
                    b->mtp_catchup(s, n0, T);
                }
                done = true;
            }
        } ma{this, s, n0, T};
        if (pf_on_ && hd_emb_) {
            kg::copy_ace(st_, b_.emb, hd_emb_, 4ull * T * E);
        } else {
            ops_->copy(L_, b_.emb, h_.emb, 4ull * T * E);
        }
        trunk(s, T);
        auto ft4 = clk();
        s.n += T;
        if (!logits) {
            ma.run();
            if (direct_) {
                manage(dev_steps_);
            }
            return;
        }
        const int64_t t0 = logits == 1 ? T - 1 : 0, nr = T - t0;
        kg::hc_read(st_, b_.S + t0 * H * E, (int) nr, (int) H, (int) E, head_read_, out_norm_, hp_.rms_eps, b_.cur);
        const int64_t nv = hp_.n_vocab;
        for (int64_t r0 = 0; r0 < nr; r0 += k_head_rows) {
            const int64_t rn = std::min(k_head_rows, nr - r0);
            mm(out_, b_.cur + r0 * E, E, rn, b_.logits, nv);
            if (am_only_) {
                head_argmax(rn);
                continue;
            }
            ops_->copy(L_, h_.logits, b_.logits, 4ull * rn * nv);
            ops_->sync(L_);
            lg.insert(lg.end(), h_.logits, h_.logits + rn * nv);
        }
        mark(ph_head);
        auto ft5 = clk();
        ma.run();
        auto ft6 = clk();
        if (direct_) {
            manage(dev_steps_);
        }
        auto ft7 = clk();
        if (pdet && T > 8) {
            std::fprintf(stderr, "[DETAIL FWD T=%lld] claim=%.1f pf_start=%.1f emb_cpu=%.1f trunk_sub=%.1f head_sync=%.1f mtp_sub=%.1f manage=%.1f TOTAL=%.1f ms\n",
                         (long long)T, dms(ft0,ft1), dms(ft1,ft2), dms(ft2,ft3), dms(ft3,ft4), dms(ft4,ft5), dms(ft5,ft6), dms(ft6,ft7), dms(ft0,ft7));
        }
    }

    // A decode or MTP-verify step (1..4 inputs, their logits) as a replayed HIP graph: the whole trunk, head,
    // optional GPU argmax, and optional MTP catch-up captured once per (sequence, key-count bucket, T, mode).
    bool use_graph() const { return graphs_ && direct_ && dev_route_max_ >= 1 && !prof_; }
    void decode_graph(dev_seq & s, int64_t T, int logits, vecf & lg) {
        const int64_t E = hp_.n_embd, H = hp_.hc, nv = hp_.n_vocab;
        const int64_t t0 = logits == 1 ? T - 1 : 0, nr = T - t0;
        const bool mtp_in_graph = mtp_on_ && !mtpt_;
        h_.pos[0] = (int32_t) s.n;
        h_.pos[1] = (int32_t) (s.n - 1);
        ops_->copy(L_, b_.emb, h_.emb, 4ull * T * E);
        ops_->copy(L_, b_.dpos, h_.pos, 8);
        int64_t cap = 256;
        while (cap < s.n + T) {
            cap *= 2;
        }
        cap = std::min<int64_t>(cap, info_.n_ctx);
        const step_gkey key{&s, cap, (int) T, logits, verify_, am_only_, mtp_in_graph};
        auto it = graphs_of_.find(key);
        if (it == graphs_of_.end()) {
            dpos_ = b_.dpos;
            cap_ = cap;
            ops_->graph_begin(L_);
            try {
                trunk(s, T);
                kg::hc_read(st_, b_.S + t0 * H * E, (int) nr, (int) H, (int) E, head_read_, out_norm_, hp_.rms_eps, b_.cur);
                mm(out_, b_.cur, E, nr, b_.logits, nv);
                if (mtp_in_graph) {
                    dpos_ = b_.dpos + 1;
                    mtp_catchup(s, s.n, T);
                }
                if (am_only_) {
                    for (int64_t r = 0; r < nr; ++r) {
                        kg::top1(st_, b_.logits + r * nv, (int) nv, b_.dwts + 3 * r);
                    }
                }
            } catch (...) {
                dpos_ = nullptr;
                (void) ops_->graph_end(L_);
                throw;
            }
            dpos_ = nullptr;
            it = graphs_of_.emplace(key, ops_->graph_end(L_)).first;
        }
        ops_->graph_launch(L_, it->second);
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            sel_n_[il] = hp_.is_moe(il) ? (int32_t) T : 0;
        }
        if (mtp_in_graph && hp_.is_moe(hp_.n_layer)) {
            sel_n_[hp_.n_layer] = (int32_t) T;
        }
        if (am_only_) {
            ops_->copy(L_, h_.logits, b_.dwts, 12ull * nr);
            ops_->sync(L_);
            for (int64_t r = 0; r < nr; ++r) {
                const float m = h_.logits[3 * r + 1];
                am_rows_.push_back(std::isfinite(m) ? (int32_t) h_.logits[3 * r] : -1);
            }
        } else {
            ops_->copy(L_, h_.logits, b_.logits, 4ull * nr * nv);
            ops_->sync(L_);
            lg.insert(lg.end(), h_.logits, h_.logits + nr * nv);
        }
        s.n += T;
        if (mtp_on_ && !mtp_in_graph) {
            mtp_catchup(s, s.n - T, T);
        }
        manage(T);
    }
    // the greedy argmax of the rn rows in b_.logits (the lowest index of the largest, as std::max_element) into
    // am_rows_: 12 bytes a row back instead of the row
    void head_argmax(int64_t rn) {
        const int64_t nv = hp_.n_vocab;
        for (int64_t r = 0; r < rn; ++r) {
            kg::top1(st_, b_.logits + r * nv, (int) nv, b_.dwts + 3 * r);
        }
        ops_->copy(L_, h_.logits, b_.dwts, 12ull * rn);
        ops_->sync(L_);
        for (int64_t r = 0; r < rn; ++r) {
            const float m = h_.logits[3 * r + 1];
            am_rows_.push_back(std::isfinite(m) ? (int32_t) h_.logits[3 * r] : -1);
        }
    }
    void drop_graphs(const dev_seq & s) {
        for (auto it = graphs_of_.begin(); it != graphs_of_.end();) {
            if (std::get<0>(it->first) == (const void *) &s) {
                ops_->graph_free(it->second);
                it = graphs_of_.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = draft_graphs_.begin(); it != draft_graphs_.end();) {
            if (std::get<0>(it->first) == (const void *) &s) {
                ops_->graph_free(it->second);
                it = draft_graphs_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // the layers over T inputs whose embedding rows are in b_.emb
    void trunk(dev_seq & s, int64_t T) {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        const float eps = hp_.rms_eps;
        kg::hc_fill(st_, b_.S, (int) T, (int) H, (int) E, b_.emb);
        mark(ph_embed);
        xpf_for_[0] = xpf_for_[1] = -1;
        xpf_wait_ = false;
        static const bool hc_fuse = !std::getenv("NC_NO_HCFUSE") || std::atoi(std::getenv("NC_NO_HCFUSE")) == 0;
        if (!hc_fuse) {
            for (uint32_t il = 0; il < hp_.n_layer; ++il) {
                const dsmall & sm = sm_[il];
                kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_attn_read, sm.attn_norm, eps, b_.cur);
                if (hp_.is_moe(il)) {
                    kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_moe_read, sm.pre_exp_norm, eps,
                                b_.shortcut);
                }
                mark(ph_hc);
                if (hp_.is_recr(il)) {
                    gdp(il, s.recr[il], T);
                    mark(ph_gdp);
                } else {
                    mqa(il, s.attn[il], s.n, T);
                    mark(ph_attn);
                }
                if (ablate_dir_) { kg::ablate_project(st_, b_.y, ablate_dir_, (int) T, (int) E, ablate_scale_); }
                kg::hc_write(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_attn_mix, sm.hc_attn_write, b_.y);
                if (hp_.has_ffn(il)) {
                    kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_ffn_read, sm.ffn_norm, eps, b_.cur);
                    mark(ph_hc);
                    if (hp_.is_moe(il)) {
                        moe(il, T);
                    } else {
                        dense_ffn(il, T);
                        mark(ph_dense);
                    }
                    if (ablate_dir_) { kg::ablate_project(st_, b_.y, ablate_dir_, (int) T, (int) E, ablate_scale_); }
                    kg::hc_write(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_ffn_mix, sm.hc_ffn_write, b_.y);
                    mark(ph_hc);
                }
            }
            (void) s;
            return;
        }
        // Fused hyper-connection pipeline: updates S and produces the next sublayer's RMSNorm inputs from registers.
        if (hp_.n_layer > 0) {
            const dsmall & sm0 = sm_[0];
            if (hp_.is_moe(0)) {
                kg::hc_read2(st_, b_.S, (int) T, (int) H, (int) E, sm0.hc_attn_read, sm0.attn_norm, b_.cur,
                             sm0.hc_moe_read, sm0.pre_exp_norm, b_.shortcut, eps);
            } else {
                kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, sm0.hc_attn_read, sm0.attn_norm, eps, b_.cur);
            }
            mark(ph_hc);
        }
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            const dsmall & sm = sm_[il];
            const bool ov = hp_.has_ffn(il) && can_overlap_moe(il, T);
            const bool pf_ov = !ov && can_overlap_moe_prefill(il, T);
            if (ov) {
                moe_stage_async(il, T);
            } else if (pf_ov) {
                moe_route_prefill_async(il, T);
            }
            if (hp_.is_recr(il)) {
                gdp(il, s.recr[il], T);
                mark(ph_gdp);
            } else {
                mqa(il, s.attn[il], s.n, T);
                mark(ph_attn);
            }
            if (ablate_dir_) { kg::ablate_project(st_, b_.y, ablate_dir_, (int) T, (int) E, ablate_scale_); }
            if (xpf_wait_) {
                kg::stream_wait(st_, xpf_ev_);
                xpf_wait_ = false;
            }
            if (hp_.has_ffn(il)) {
                kg::hc_write_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_attn_mix, sm.hc_attn_write, b_.y,
                                  sm.hc_ffn_read, sm.ffn_norm, eps, b_.cur);
                mark(ph_hc);
                if (ov) {
                    moe_finish_async(il, T);
                } else if (pf_ov) {
                    moe_finish_prefill_async(il, T);
                } else if (hp_.is_moe(il)) {
                    moe(il, T);
                } else {
                    dense_ffn(il, T);
                    mark(ph_dense);
                }
                if (ablate_dir_) { kg::ablate_project(st_, b_.y, ablate_dir_, (int) T, (int) E, ablate_scale_); }
                if (il + 1 < hp_.n_layer) {
                    const dsmall & nsm = sm_[il + 1];
                    if (hp_.is_moe(il + 1)) {
                        kg::hc_write_read2(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_ffn_mix, sm.hc_ffn_write, b_.y,
                                           nsm.hc_attn_read, nsm.attn_norm, b_.cur, nsm.hc_moe_read, nsm.pre_exp_norm,
                                           b_.shortcut, eps);
                    } else {
                        kg::hc_write_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_ffn_mix, sm.hc_ffn_write, b_.y,
                                          nsm.hc_attn_read, nsm.attn_norm, eps, b_.cur);
                    }
                } else {
                    kg::hc_write(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_ffn_mix, sm.hc_ffn_write, b_.y);
                }
                mark(ph_hc);
            } else {
                if (il + 1 < hp_.n_layer) {
                    const dsmall & nsm = sm_[il + 1];
                    if (hp_.is_moe(il + 1)) {
                        kg::hc_write_read2(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_attn_mix, sm.hc_attn_write, b_.y,
                                           nsm.hc_attn_read, nsm.attn_norm, b_.cur, nsm.hc_moe_read, nsm.pre_exp_norm,
                                           b_.shortcut, eps);
                    } else {
                        kg::hc_write_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_attn_mix, sm.hc_attn_write, b_.y,
                                          nsm.hc_attn_read, nsm.attn_norm, eps, b_.cur);
                    }
                } else {
                    kg::hc_write(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_attn_mix, sm.hc_attn_write, b_.y);
                }
                mark(ph_hc);
            }
        }
        (void) s;
    }

    // the phase profile: mark(p) waits for the device and books the time since the last mark to p
    void mark(int p) {
        if (!prof_) {
            return;
        }
        if (prof_gpu_) {
            // NC_PROF=2: a timestamp on the stream, no wait; prof_flush() books them
            if (ev_used_ == ev_.size()) {
                ev_.push_back(kg::event_new());
            }
            kg::event_record(st_, ev_[ev_used_]);
            ev_ph_.resize(ev_.size());
            ev_ph_[ev_used_++] = p;
            if (ev_used_ >= 4096) {
                prof_flush();
            }
            return;
        }
        ops_->sync(L_);
        const auto now = std::chrono::steady_clock::now();
        prof_t_[p] += std::chrono::duration<double>(now - prof_last_).count();
        prof_last_ = now;
    }
    void prof_flush() {
        if (!prof_gpu_ || ev_used_ == 0) {
            return;
        }
        ops_->sync(L_);
        static const bool pdet = std::getenv("NC_PROF_DETAIL") && std::atoi(std::getenv("NC_PROF_DETAIL")) != 0;
        for (size_t i = 1; i < ev_used_; ++i) {
            const double ms = kg::event_ms(ev_[i - 1], ev_[i]);
            prof_t_[ev_ph_[i]] += 1e-3 * ms;
            if (pdet && (ev_ph_[i] == ph_route || ev_ph_[i] == ph_eup || ms > 25.0)) {
                std::fprintf(stderr, "  [ev %3zu] %-8s %6.2f ms\n", i, k_ph_name[ev_ph_[i]], ms);
            }
        }
        // the last stays the first of the next round
        std::swap(ev_[0], ev_[ev_used_ - 1]);
        ev_used_ = 1;
    }
    bool prof_ = false, prof_gpu_ = false;
    std::vector<void *> ev_;
    std::vector<int> ev_ph_;
    size_t ev_used_ = 0;
    double prof_t_[ph_n] = {};
    std::chrono::steady_clock::time_point prof_last_ = std::chrono::steady_clock::now();

    struct dbufs {
        float *S, *cur, *shortcut, *y, *tmp, *emb, *qkv, *mixed, *beta, *alpha, *gate, *gout;
        float *kt = nullptr, *vt = nullptr, *ikt = nullptr, *pvpart = nullptr, *codes = nullptr;
        float *q, *aout, *iq, *iw, *xn, *ffu, *rlog, *lat, *routed, *gath, *eu, *eo, *wts, *sc, *isc, *logits;
        int32_t *rows, *pos, *ident, *tiles, *dsel, *upd_idx, *dpos;
        int64_t tiles_stride = 0;
        uint8_t * xq8 = nullptr;  // a prompt step's int8 inputs of n_embd for the Q8_0 GEMMs (shared across them)
        uint64_t  xq8_bytes = 0;
        int32_t * psel = nullptr;  // a prompt step's routing (device top-k)
        float * hm = nullptr, * mres = nullptr;  // the MTP block's
        float * pwts = nullptr;
        void * x8 = nullptr;
        float * dwts;
        const uint8_t ** upd_val;
        const uint8_t ** ptab;  // a prompt step's table (the same layout)
        const uint8_t ** etab;  // [layer][up 512 | down 512]: the device address of each cached expert's rows
        uint8_t * keep;
        int32_t * kidx = nullptr, * kcnt = nullptr;  // the decode attention's lists of kept keys [kidx_t][top_k]
        int32_t * pcnt = nullptr;  // a prompt step's: how many keys each input's list holds (the lists: in keep's room)
        int64_t kidx_t = 0;
        int64_t sc_n = 0, isc_n = 0;  // the score buffers' floats
        int32_t eu_rows = 0;          // the routed experts' intermediate rows a launch
    };
    struct hbufs {
        float *emb, *rlog, *isc, *logits;
        int32_t * idx, * tiles, * selring, * upd_idx, * pos, * psel;
        float * pwts;
        const uint8_t ** etab, ** upd_val;
        uint8_t * keep;
    };

    const model &                m_;
    const hparams &              hp_;
    gpu_options                  o_;
    std::unique_ptr<q4_dev_ops>  ops_;
    q4g_ops_base *               base_ = nullptr;
    q4_launch                    L_{0, q4_queue_compute};
    void *                       st_ = nullptr;
    q4::backend_info             info_;
    q4::backend_counters         counters_;
    std::vector<dsmall>          sm_;
    std::vector<dlayer>          dl_;
    float *                      ablate_dir_   = nullptr;
    float                        ablate_scale_ = 0.0f;
    float *                      out_norm_ = nullptr, * head_read_ = nullptr, * ones_ = nullptr;
    q4_wdesc                     out_;
    dbufs                        b_{};
    hbufs                        h_{};
    const uint8_t *              hd_emb_ = nullptr, * hd_idx_ = nullptr, * hd_etab_ = nullptr, * hd_tiles_ = nullptr;
    uint8_t *                    hd_psel_ = nullptr, * hd_pwts_ = nullptr;
    std::vector<std::pair<void *, q4_mem>> allocs_;
    uint8_t *                    staging_ = nullptr;
    uint64_t                     staging_bytes_ = 0;
    uint64_t                     dense_dev_ = 0, vram_used_ = 0;
    uint64_t                     vb_weights_ = 0, vb_act_ = 0, vb_kv_ = 0, vb_pool_ = 0;  // vram_line()'s parts
    // the expert cache
    uint8_t *                    slots_ = nullptr, * stream_ = nullptr, * stream_up_ = nullptr, * stream_dn_ = nullptr;
    uint64_t                     slot_bytes_ = 0, max_up_bytes_ = 0, up_off_ = 0;
    int64_t                      n_slots_ = 0;
    int                          ring_n_ = 1;
    std::vector<int64_t>         slot_key_;
    std::vector<uint64_t>        slot_tick_;
    std::vector<int32_t>         slot_of_, free_slots_;
    uint64_t                     tick_ = 0, uploads_ = 0;
    bool                         direct_ = false, fast_ = false, grouped_ = true;
    std::map<const gguf_tensor *, const uint8_t *> hdev_;  // an expert tensor's rows at their device address
    std::vector<const uint8_t *> htab_;                     // the host's copy of the expert table
    std::vector<float>           score_;                    // [layer][expert]: uses, decaying
    std::vector<uint64_t>        used_step_;                // [layer][expert]: the last step that used it
    uint64_t                     step_ = 0;
    int                          adapt_ = std::getenv("NC_ADAPT") ? std::atoi(std::getenv("NC_ADAPT")) : 32;
    int                          adapt_pp_ = 512;
    float                        decay_ = std::getenv("NC_DECAY") ? (float) std::atof(std::getenv("NC_DECAY")) : 0.985f;
    float                        margin_ = std::getenv("NC_MARGIN") ? (float) std::atof(std::getenv("NC_MARGIN")) : 0.25f;
    int64_t                      mtp_vocab_ = std::getenv("NC_MTP_VOCAB") ? std::atoll(std::getenv("NC_MTP_VOCAB")) : 0;
    int64_t                      dev_steps_ = 0;
    int64_t                      k_chunk = k_chunk_def;
    const int32_t *              dpos_ = nullptr;
    const float *                x8_scope_ = nullptr, * x8_x_ = nullptr;  // x8_shared()
    int64_t                      x8_n_ = 0, x8_T_ = 0;
    std::vector<std::vector<dev_attn>> kv_sets_;  // the sequences' K/V buffers (alloc_kv_sets)
    std::vector<int32_t>         kv_owner_;       // the sequence holding each set (-1: none)
    std::vector<uint8_t *>       lent_ptr_;       // the lent slots (index n_slots_ + i): where, the longest sequence
    std::vector<int64_t>         lent_limit_;     // of their set they stay valid with, their set, dead (in K/V use)
    std::vector<int>             lent_set_;
    std::vector<char>            lent_dead_;
    uint64_t                     lent_reclaims_ = 0;
    int64_t                      stream_n_ = 0;
    dbufs                     b_small_{}, b_big_{};  // the step buffers: decode, prompt (in the arena)
    int64_t                      small_T_ = 8;
    bool                         mtp_on_ = false;
    bool                         verify_ = false;
    // NC_STAGE=n (default 40, 0: off): VRAM slots a decode step's missed experts are copied into before use
    int                          stage_n_ = 0;
    uint8_t *                    stage_ = nullptr;
    const uint8_t **             stage_tab_ = nullptr;
    std::vector<std::pair<const uint8_t *, const uint8_t *>> hrange_;  // a layer's up rows on the host (device address)
    bool                         am_only_ = false;  // append(): the argmax rows only (fast_greedy_argmax)
    std::vector<int32_t>         am_rows_;
    // NC_MTPT=1: the MTP block's times (synced), printed at exit
    bool                         mtpt_ = std::getenv("NC_MTPT") != nullptr;
    double                       mtpt_cu_[9] = {}, mtpt_blk_ = 0, mtpt_head_ = 0, mtpt_wait_[2] = {}, mtpt_wk_ = 0;
    int64_t                      mtpt_cn_[9] = {}, mtpt_dn_ = 0;
    struct mtpt_print {
        const gpu_backend * b;
        ~mtpt_print() {
            if (!b->mtpt_) return;
            std::fprintf(stderr, "MTP block: draft steps %lld, block %.2f ms, head %.2f ms each\n", (long long) b->mtpt_dn_,
                         1e3 * b->mtpt_blk_ / std::max<int64_t>(1, b->mtpt_dn_), 1e3 * b->mtpt_head_ / std::max<int64_t>(1, b->mtpt_dn_));
            std::fprintf(stderr, "  the wait at a round's first draft %.2f s, after window_keep %.2f s\n", b->mtpt_wait_[1], b->mtpt_wk_);
            for (int t = 1; t <= 8; ++t)
                if (b->mtpt_cn_[t]) std::fprintf(stderr, "  catch-up T=%d: %lld, %.2f ms each\n", t, (long long) b->mtpt_cn_[t], 1e3 * b->mtpt_cu_[t] / b->mtpt_cn_[t]);
        }
    } mtpt_pr_{this};  // the append in progress keeps a verify window's states
    int32_t                      win_seq_ = -1;
    int64_t                      win_n0_ = 0, win_T_ = 0;
    std::vector<float *>         win_s_, win_conv_, win_x_;
    float *                      win_h_ = nullptr;
    void *                       x8n_ = nullptr;  // gemvn's int8 inputs
    float *                      mtp_ne_ = nullptr, * mtp_nh_ = nullptr, * mtp_on_norm_ = nullptr;
    q4_wdesc                     mtp_eh_{};
    int32_t                      draft_k_ = 0;
    static constexpr int32_t     SPEC_ROWS = 16;
    std::vector<int32_t>         sel_n_;  // the decode routing's rows a layer holds in h_.selring this step
    bool                         host_route_ = false;  // NC_HOSTROUTE=1: a prompt step's top-k on the host
    uint8_t *                    arena_ = nullptr;
    uint64_t                     arena_bytes_ = 0;
    int64_t                      n_arena_ = 0;
    int64_t                      arena_T_ = 0;
    double                       hs_timeout_ms_ = 50.0;  // NC_HS_TIMEOUT_MS: the longest a layer waits for the stager     // the inputs the claimed part of the arena holds buffers for
    bool                         arena_busy_ = true;   // a prompt step holds the arena (its slots dead)
    // background moves at decode (pend_*): the copies on the copy stream, the table switched when they are done
    std::vector<std::pair<int32_t, int64_t>> pend_;    // (slot, key)
    std::vector<char>            pend_key_;
    void *                       pend_ev_ = nullptr, * tbl_ev_ = nullptr;   // the stream ring's slots (NC_STREAM_SLOTS, at least n_expert)
    void *                       cs_ = nullptr;   // the copy stream (pf_*)
    void *                       ms_ = nullptr;   // MoE async PCIe staging stream (overlaps with gdp/mqa/shared)
    void *                       ms_fork_ = nullptr;
    void *                       ms_done_ = nullptr;
    // the cross-layer expert prefetch (alloc_stage)
    bool                         xpf_on_ = false, xpf_wait_ = false;
    int                          xpf_n_ = 0, xpf_buf_ = 0, xpf_for_[2] = {-1, -1};
    uint8_t *                    xpf_stage_[2] = {nullptr, nullptr};
    const uint8_t **             xpf_tab_[2] = {nullptr, nullptr};
    int32_t *                    xpf_sel_[2] = {nullptr, nullptr};
    float *                      xpf_x_[2] = {nullptr, nullptr}, * xpf_rlog_ = nullptr, * xpf_wts_ = nullptr;
    void *                       xpf_ev_ = nullptr;
    std::vector<int>             next_moe_;
    // the host stager (hs_alloc)
    bool                         hs_on_ = false, hs_step_ = false;
    int                          hs_n_ = 32, hs_pf_ = 24, hs_patch_stride_ = 0;
    uint8_t *                    hs_region_[2] = {nullptr, nullptr};
    uint32_t *                   hs_flags_h_ = nullptr, * hs_flags_d_ = nullptr, * hs_patch_h_ = nullptr,
                                 * hs_patch_d_ = nullptr, * hs_done_d_ = nullptr, * hs_done_h_ = nullptr,
                                 * hs_ok_d_ = nullptr, * hs_late_h_ = nullptr, * hs_late_d_ = nullptr,
                                 * hs_tag_d_ = nullptr, * hs_tag_h_ = nullptr;
    int32_t *                    hs_sel_h_ = nullptr, * hs_sel_d_ = nullptr, * hs_psel_ = nullptr;
    float *                      hs_pwts_ = nullptr;
    void *                       hs_dm_ = nullptr;
    uint32_t                     hs_tag_ = 0;
    std::vector<std::vector<std::pair<int32_t, const uint8_t *>>> hs_pre_;
    std::vector<int>             hs_ord_;
    std::thread                  hs_thr_, hs_wd_;
    bool                         hs_watch_on_ = false;
    std::atomic<uint32_t>        hs_ev_n_{0};
    hs_ev                        hs_ring_[k_hs_ring] = {};
    std::atomic<double>          hs_sync_t0_{0.0};
    std::atomic<int>             hs_sync_what_{0};
    std::mutex                   hs_mu_;
    std::condition_variable      hs_cv_;
    hs_job                       hs_jobq_;
    bool                         hs_has_job_ = false, hs_busy_ = false;
    std::atomic<bool>            hs_quit_{false};
    uint64_t                     hs_miss_ = 0, hs_pfhit_ = 0, hs_copies_ = 0, hs_pfcopies_ = 0, hs_landn_ = 0;
    int                          hs_land_ = 0;                  // NC_HS_LAND: landing pads kept (0: off)
    std::vector<int32_t>         hs_pads_;                      // empty cache slots the stager may copy misses into
    size_t                       hs_pad_i_ = 0;                 // the pads the stager used this step (the first ones)
    std::vector<float>           hs_pad_sc_;                    // the score a miss must beat to land in each pad
    std::vector<std::pair<int32_t, int64_t>> hs_landed_;      // (slot, key) landed this step
    bool                         xpf_stats_ = false;
    int32_t *                    h_xpf_ = nullptr;
    uint8_t *                    hd_xpf_ = nullptr;
    uint64_t                     xpf_hit_ = 0, xpf_tot_ = 0, xpf_mhit_ = 0, xpf_mtot_ = 0;
    uint32_t first_moe() const {
        for (uint32_t il = 0; il < hp_.n_layer; ++il) if (hp_.is_moe(il)) return il;
        return 0;
    }
    struct xpf_print {
        const gpu_backend * b;
        ~xpf_print() {
            if (b->xpf_stats_) {
                std::fprintf(stderr, "xpf: predicted %.1f%% of the selections, %.1f%% of the misses (%llu)\n",
                             100.0 * b->xpf_hit_ / std::max<uint64_t>(1, b->xpf_tot_),
                             100.0 * b->xpf_mhit_ / std::max<uint64_t>(1, b->xpf_mtot_), (unsigned long long) b->xpf_mtot_);
            }
        }
    } xpf_pr_{this};
    void *                       pf_route_ev_ = nullptr;
    void *                       pf_idx_ev_[2] = {nullptr, nullptr};
    bool                         pf_idx_armed_[2] = {false, false};
    int64_t                      idx_stride_ = 0;
    std::vector<int32_t>         sort_cnt_, sort_cur_;
    std::vector<std::pair<int32_t, int32_t>> sort_runs_;
    bool                         moe_overlap_ = true;
    std::vector<int32_t>         mtp_draft_sel_;
    float                        mtp_boost_ = std::getenv("NC_MTP_BOOST") ? (float) std::atof(std::getenv("NC_MTP_BOOST")) : 1.0f;
    std::vector<void *>          pf_ready_, pf_done_;
    std::vector<uint64_t>        pf_done_step_, pf_waited_step_;
    std::vector<int32_t>         pf_slot_;
    std::vector<int>             ring_owner_;
    std::vector<std::pair<uint32_t, int32_t>> pf_queue_;
    size_t                       pf_qi_ = 0;
    int64_t                      ring_head_ = 0, pf_min_ = 512;
    uint64_t                     pf_copies_ = 0;
    bool                         pf_on_ = false;  // a graph capture: the position on the device
    bool                         graphs_ = true;
    using step_gkey = std::tuple<const void *, int64_t, int, int, bool, bool, bool>;
    using draft_gkey = std::tuple<const void *, int64_t, bool, int64_t>;
    std::map<step_gkey, int>     graphs_of_;     // (seq, cap, T, logits, verify, am_only, mtp_in_graph) -> graph
    std::map<draft_gkey, int>    draft_graphs_;  // (seq, cap, first_k, draft_nv) -> MTP draft graph
    int64_t                      cap_ = 0;         // and the key count its grids are sized for
    bool                         fakehit_ = false, fast_down_ = true;
    bool                         gemv1_ = !std::getenv("NC_GEMV1") || std::atoi(std::getenv("NC_GEMV1")) != 0;
    int                          prec_ = 1;
    int64_t                      dev_route_max_ = std::getenv("NC_DEVROUTE") ? std::atoi(std::getenv("NC_DEVROUTE")) : 8;           // inputs of this step routed on the device (0: the host)
    std::vector<const void *>    registered_;
    std::map<int32_t, dev_seq>   seqs_;
    std::map<int32_t, dev_rp>    rps_;
    uint64_t                     fixed_ = 0, per_input_ = 0;
};

}  // namespace

std::string gpu_vram_line(const q4::backend & be) {
    const auto * g = dynamic_cast<const gpu_backend *>(&be);
    return g ? g->vram_line() : std::string();
}

std::unique_ptr<q4::backend> make_gpu_backend(const model & m, const gpu_options & o) {
    return std::unique_ptr<q4::backend>(new gpu_backend(m, o));
}

}  // namespace nc
