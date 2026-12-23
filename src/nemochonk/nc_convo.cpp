// Project Maya - qwen4moe
//
// The conversation state of the protocol loop: see nc_convo.h. The file layout is docs/qwen4moe/STATE.md section 4.

#include <chrono>
#include "nc_convo.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <system_error>
#include <utility>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace nc {

namespace {

std::string fmt(const char * f, ...) {
    char    b[512];
    va_list ap;
    va_start(ap, f);
    const int n = std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return n < 0 ? std::string() : std::string(b, (size_t) std::min<int>(n, (int) sizeof b - 1));
}

double mib(uint64_t b) {
    return (double) b / (1024.0 * 1024.0);
}

const char     FILE_MAGIC[4] = {'Q', '4', 'C', 'V'};
const uint32_t FILE_VERSION  = 1;

// --- little-endian bytes ---------------------------------------------------------------------------------------
void put_u8(std::vector<uint8_t> & o, uint8_t v) {
    o.push_back(v);
}

void put_u32(std::vector<uint8_t> & o, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_u64(std::vector<uint8_t> & o, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_bytes(std::vector<uint8_t> & o, const std::vector<uint8_t> & b) {
    put_u64(o, (uint64_t) b.size());
    o.insert(o.end(), b.begin(), b.end());
}

// A reader that checks every length against the bytes left before it uses it.
struct reader {
    const uint8_t * p;
    size_t          left;

    void need(uint64_t n) const {
        if (n > (uint64_t) left) {
            throw error("cut short");
        }
    }
    uint8_t u8() {
        need(1);
        const uint8_t v = p[0];
        ++p;
        --left;
        return v;
    }
    uint32_t u32() {
        need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= (uint32_t) p[i] << (8 * i);
        }
        p += 4;
        left -= 4;
        return v;
    }
    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= (uint64_t) p[i] << (8 * i);
        }
        p += 8;
        left -= 8;
        return v;
    }
    // n bytes in place
    const uint8_t * take(uint64_t n) {
        need(n);
        const uint8_t * at = p;
        p += n;
        left -= (size_t) n;
        return at;
    }
};

// The spill files' check: a 4-lane 64-bit multiply-rotate hash (several GB/s; the files are this process's own,
// so it guards against a damaged disk, not against a forger).
struct fast_hash {
    uint64_t h[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
    uint64_t n    = 0;
    static uint64_t mix(uint64_t a, uint64_t w) {
        a ^= w * 0x87C37B91114253D5ull;
        a = (a << 31) | (a >> 33);
        return a * 0x4CF5AD432745937Full;
    }
    void add(const uint8_t * p, size_t len) {
        n += len;
        size_t i = 0;
        for (; i + 32 <= len; i += 32) {
            uint64_t w[4];
            std::memcpy(w, p + i, 32);
            h[0] = mix(h[0], w[0]);
            h[1] = mix(h[1], w[1]);
            h[2] = mix(h[2], w[2]);
            h[3] = mix(h[3], w[3]);
        }
        for (; i < len; ++i) {
            h[0] = mix(h[0], (uint64_t) p[i] + 0x100u);
        }
    }
    uint64_t value() const { return mix(mix(mix(mix(h[0], h[1]), h[2]), h[3]), n); }
};

}  // namespace

uint32_t crc32_of(const uint8_t * data, size_t n, uint32_t crc) {
    static uint32_t table[256];
    static bool     made = [] {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            table[i] = c;
        }
        return true;
    }();
    (void) made;
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

struct convo::impl {
    struct point {
        int32_t  id    = -1;
        int64_t  pos   = 0;
        uint64_t used  = 0;
        uint64_t bytes = 0;
        bool     root  = false;
        bool     prot  = false;  // the current prompt's len - 1 or last-turn point: given up just before the root
    };
    struct kept_point {
        int64_t              pos  = 0;
        bool                 root = false;
        std::vector<uint8_t> bytes;
    };
    struct kept_conv {
        std::vector<int32_t>      hist;
        std::vector<picture_mark> pics;
        std::vector<uint8_t>      state;
        std::vector<kept_point>   pts;
        uint64_t                  used   = 0;
        bool                      pinned = false;
        bool                      locked = false;  // keep_lock: state and points are mlock'ed

        // keep_lock: the bytes stay in RAM (a kept conversation is cold memory the kernel would swap out first,
        // and taking it back would then read it from swap). Best effort: a refused lock leaves it swappable.
        void lock_mem() {
#if defined(__linux__)
            if (locked) { return; }
            bool ok = state.empty() || mlock(state.data(), state.size()) == 0;
            for (const kept_point & k : pts) {
                ok = (k.bytes.empty() || mlock(k.bytes.data(), k.bytes.size()) == 0) && ok;
            }
            locked = true;
            if (!ok) {
                static bool said = false;
                if (!said) {
                    said = true;
                    std::fprintf(stderr, "maya-nemochonk: slots: could not lock a kept conversation in RAM "
                                         "(RLIMIT_MEMLOCK?); it stays swappable\n");
                }
            }
#endif
        }
        void unlock_mem() {
#if defined(__linux__)
            if (!locked) { return; }
            if (!state.empty()) { (void) munlock(state.data(), state.size()); }
            for (const kept_point & k : pts) {
                if (!k.bytes.empty()) { (void) munlock(k.bytes.data(), k.bytes.size()); }
            }
            locked = false;
#endif
        }

        uint64_t bytes() const {
            uint64_t b = state.size() + hist.size() * sizeof(int32_t);
            for (const kept_point & k : pts) {
                b += k.bytes.size();
            }
            return b;
        }
    };

    backend &     be;
    convo_options o;
    log_fn        log;
    bool          io       = false;
    uint64_t      fallback = 1;  // a point's size when the backend does not say

    int32_t                   seq = -1;
    std::vector<int32_t>      live;
    std::vector<picture_mark> live_pics;
    std::vector<picture_mark> pending_pics;
    std::vector<point>        pts;
    uint64_t             pts_bytes = 0;
    uint64_t             tick      = 0;
    bool                 pinned    = false;
    int64_t              written_n = 0;
    std::vector<int64_t> plan_roots;  // the root points planned for the read in flight
    std::vector<int64_t> plan_prot;   // its len - 1 and last-turn points

    std::vector<kept_conv> kept;
    uint64_t               kept_b = 0;

    // a spill file being written by a thread of its own (the request that made it goes on meanwhile)
    struct spill_job {
        kept_conv             c;  // its bytes, freed once written
        std::filesystem::path file;
        std::string           key;
        bool                  ok  = false;
        uint64_t              out = 0;
        double                ms  = 0.0;
    };
    // kept conversations written to the spill directory: what they are matched by stays in RAM
    struct spilled_conv {
        std::vector<int32_t>       hist;
        std::vector<int64_t>       positions;  // its restore points'
        uint64_t                   used  = 0;
        uint64_t                   bytes = 0;  // the file's (an estimate while it is written)
        std::filesystem::path      file;
        std::shared_ptr<spill_job> job;   // set while written
        std::future<void>          done;  // its thread
    };
    std::vector<spilled_conv> spilled;
    uint64_t                  spilled_b = 0;
    // the steering setting the live and kept conversations were read with (set_steer); 0 = none
    uint32_t steer_key  = 0;
    bool     steer_seen = false;

    impl(backend & b, const convo_options & opt, log_fn l) : be(b), o(opt), log(std::move(l)) {
        io       = be.state_io();
        fallback = std::max<uint64_t>(1, be.memory().state_per_seq);
        spill_start();
    }
    ~impl() { spill_clear(); }

    void say(const std::string & s) {
        if (log) {
            log(s);
        }
    }

    int32_t get_seq() {
        if (seq < 0) {
            seq = be.seq_new();
            live.clear();
        }
        return seq;
    }

    // --- restore points ----------------------------------------------------------------------------------------
    bool points_on() const { return o.points_max > 0 && o.points_bytes > 0; }

    uint64_t cost_at(int64_t pos) const {
        const uint64_t b = be.rp_bytes_at(pos);
        return b > 0 ? b : fallback;
    }

    void free_point(size_t i) {
        const int32_t id = pts[i].id;
        pts_bytes -= std::min(pts_bytes, pts[i].bytes);
        pts.erase(pts.begin() + (ptrdiff_t) i);
        be.rp_free(id);
    }

    void free_above(int64_t p) {
        for (size_t i = 0; i < pts.size();) {
            if (pts[i].pos > p) {
                free_point(i);
            } else {
                ++i;
            }
        }
    }

    void free_all_points() {
        try {
            free_above(-1);
        } catch (...) {
            pts.clear();
            pts_bytes = 0;
        }
    }

    // gives up the least recently used point: the current prompt's len - 1 and last-turn points only when no other
    // is left, a root one after them; passes < 3 stops earlier (1: neither, 2: no root); false: none left
    bool evict_one(size_t keep = SIZE_MAX, int passes = 3) {
        size_t lru = SIZE_MAX;
        for (int pass = 0; pass < passes && lru == SIZE_MAX; ++pass) {
            for (size_t i = 0; i < pts.size(); ++i) {
                if (i == keep || (pass < 2 && pts[i].root) || (pass == 0 && pts[i].prot)) {
                    continue;
                }
                if (lru == SIZE_MAX || pts[i].used < pts[lru].used) {
                    lru = i;
                }
            }
        }
        if (lru == SIZE_MAX) {
            return false;
        }
        free_point(lru);
        return true;
    }

    bool over(size_t n_more, uint64_t b_more) const {
        return pts.size() + n_more > (size_t) std::max(0, o.points_max) || b_more > o.points_bytes ||
               pts_bytes > o.points_bytes - b_more;
    }

    // Room for n_more points holding b_more bytes, by giving up points; false when even none left is not enough.
    bool make_room(size_t n_more, uint64_t b_more, int passes = 3) {
        while (over(n_more, b_more)) {
            if (!evict_one(SIZE_MAX, passes)) {
                return false;
            }
        }
        return true;
    }

    // Keeps a point the backend took (room was made for it); a backend that says more than it planned is held to the
    // budget at once, the new point given up last.
    void add_point(const restore_point & rp, bool root, bool prot = false, int passes = 3) {
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == rp.pos) {  // (a newer copy of the same state)
                free_point(i);
                break;
            }
        }
        const uint64_t bytes = rp.bytes > 0 ? rp.bytes : fallback;
        if (!points_on() || bytes > o.points_bytes) {
            be.rp_free(rp.id);
            return;
        }
        pts.push_back(point{rp.id, rp.pos, ++tick, bytes, root, prot});
        pts_bytes += bytes;
        while (over(0, 0) && evict_one(pts.size() - 1, passes)) {
        }
        if (over(0, 0)) {
            free_point(pts.size() - 1);
        }
    }

    // takes a point at the live sequence's length, room made first (by the points evict_one's passes may give up)
    void take_here(bool root, bool prot = false, int passes = 3) {
        const int64_t  len  = (int64_t) live.size();
        const uint64_t cost = cost_at(len);
        if (!points_on() || len <= 0 || cost > o.points_bytes) {
            return;
        }
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == len) {  // the same state: freed before its replacement is taken
                free_point(i);
                break;
            }
        }
        if (!make_room(1, cost, passes)) {
            return;
        }
        add_point(be.rp_take(get_seq()), root, prot, passes);
    }

    static std::vector<picture_mark> filter_pics_before(const std::vector<picture_mark> & pics, int64_t len) {
        std::vector<picture_mark> out;
        for (const picture_mark & p : pics) {
            if (p.start < len) {
                out.push_back(p);
            }
        }
        return out;
    }

    // --- where a prompt can go on from -------------------------------------------------------------------------
    // the longest usable prefix of ids (shorter than ids, and not past reuse_cap) that a history and its points reach;
    // *at_point: the position of the point used (-1: the history goes on as it is)
    static int64_t reach(const std::vector<int32_t> & hist, const std::vector<int64_t> & positions,
                         const std::vector<int32_t> & ids, int64_t * at_point, int64_t reuse_cap = INT64_MAX) {
        const int64_t n   = (int64_t) ids.size();
        const int64_t cap = std::max<int64_t>(0, std::min<int64_t>(reuse_cap, n));
        const int64_t m   = std::min<int64_t>((int64_t) hist.size(), cap);
        int64_t       lcp = 0;
        while (lcp < m && hist[(size_t) lcp] == ids[(size_t) lcp]) {
            ++lcp;
        }
        *at_point = -1;
        if (lcp == (int64_t) hist.size() && lcp < n) {
            return lcp;
        }
        int64_t best = -1;
        for (int64_t p : positions) {
            if (p <= lcp && p < n && p > best) {
                best = p;
            }
        }
        if (best >= 0) {
            *at_point = best;
            return best;
        }
        return 0;
    }

    std::vector<int64_t> live_positions() const {
        std::vector<int64_t> v;
        for (const point & p : pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    static std::vector<int64_t> kept_positions(const kept_conv & c) {
        std::vector<int64_t> v;
        for (const kept_point & p : c.pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    // --- the spill directory -----------------------------------------------------------------------------------
    static constexpr char     SPILL_MAGIC[4] = {'N', 'C', 'S', 'P'};
    static constexpr uint32_t SPILL_VERSION  = 1;

    bool spill_on() const { return io && !o.spill_dir.empty() && o.spill_bytes > 0; }

    static std::string spill_prefix() {
#if defined(__linux__)
        return fmt("maya-nc-spill-%ld-", (long) getpid());
#else
        return "maya-nc-spill-0-";
#endif
    }

    // the directory made; files another process left there (killed, never cleaned up) removed
    void spill_start() {
        if (!spill_on()) {
            return;
        }
        std::error_code ec;
        const std::filesystem::path d = std::filesystem::u8path(o.spill_dir);
        std::filesystem::create_directories(d, ec);
        size_t gone = 0;
        const std::string mine = spill_prefix();
        for (const auto & e : std::filesystem::directory_iterator(d, ec)) {
            const std::string n = e.path().filename().string();
            if (n.rfind("maya-nc-spill-", 0) == 0 && n.rfind(mine, 0) != 0 && n.size() > 4 &&
                n.compare(n.size() - 4, 4, ".bin") == 0) {
                std::error_code ec2;
                gone += std::filesystem::remove(e.path(), ec2) ? 1 : 0;
            }
        }
        say(fmt("maya-nemochonk: slots: spill directory %s, up to %.0f MiB", o.spill_dir.c_str(), mib(o.spill_bytes)) +
            (gone ? fmt(" (%zu old file%s removed)", gone, gone == 1 ? "" : "s") : std::string()));
    }

    // waits for spilled[i]'s file to be written; false: it could not be (the entry is then useless)
    bool spill_wait(size_t i) {
        spilled_conv & s = spilled[i];
        if (!s.job) {
            return true;
        }
        s.done.wait();
        const bool ok = s.job->ok;
        if (ok) {
            spilled_b -= std::min(spilled_b, s.bytes);
            s.bytes = s.job->out;
            spilled_b += s.bytes;
            say(fmt("maya-nemochonk: slots: moved a kept conversation of %zu tokens to disk (%.1f MiB in %.0f ms; "
                    "%zu there, %.1f MiB)", s.hist.size(), mib(s.bytes), s.job->ms, spilled.size(), mib(spilled_b)));
        } else {
            say("maya-nemochonk: slots: could not write a kept conversation to " + s.file.string() +
                " (it is given up)");
        }
        s.job.reset();
        return ok;
    }

    // the written files said in the log, the failed ones given up (never waits)
    void spill_reap() {
        for (size_t i = 0; i < spilled.size();) {
            if (spilled[i].job &&
                spilled[i].done.wait_for(std::chrono::seconds(0)) == std::future_status::ready && !spill_wait(i)) {
                spill_erase(i);
                continue;
            }
            ++i;
        }
    }

    void spill_erase(size_t i) {
        if (spilled[i].job) {
            spilled[i].done.wait();
            spilled[i].job.reset();
        }
        std::error_code ec;
        std::filesystem::remove(spilled[i].file, ec);
        spilled_b -= std::min(spilled_b, spilled[i].bytes);
        spilled.erase(spilled.begin() + (ptrdiff_t) i);
    }

    void spill_clear() {
        try {
            while (!spilled.empty()) {
                spill_erase(spilled.size() - 1);
            }
        } catch (...) {
        }
    }

    // writes c to f (the thread's part: no log, no state of the convo touched); out: the bytes written
    static bool spill_write_file(const kept_conv & c, const std::filesystem::path & f, const std::string & key,
                                 uint64_t & out) {
        std::FILE * fp = std::fopen(f.c_str(), "wb");
        if (!fp) {
            return false;
        }
        fast_hash h;
        bool      ok = true;
        out          = 0;
        auto w       = [&](const void * p, size_t n) {
            if (ok && n > 0) {
                ok = std::fwrite(p, 1, n, fp) == n;
                h.add((const uint8_t *) p, n);
                out += n;
            }
        };
        auto w64 = [&](uint64_t v) { w(&v, 8); };
        w(SPILL_MAGIC, 4);
        const uint32_t ver = SPILL_VERSION;
        w(&ver, 4);
        w64(key.size());
        w(key.data(), key.size());
        w64(c.hist.size());
        w(c.hist.data(), c.hist.size() * sizeof(int32_t));
        w64(c.state.size());
        w(c.state.data(), c.state.size());
        w64(c.pts.size());
        for (const kept_point & k : c.pts) {
            w64((uint64_t) k.pos);
            w64(k.root ? 1 : 0);
            w64(k.bytes.size());
            w(k.bytes.data(), k.bytes.size());
        }
        const uint64_t hv = h.value();
        ok = ok && std::fwrite(&hv, 1, 8, fp) == 8;
        out += 8;
        ok = std::fflush(fp) == 0 && ok;
#if defined(__linux__)
        // on disk, then out of the page cache: a spilled conversation is cold, and its pages would push the
        // engine's own memory out
        ok = ok && fdatasync(fileno(fp)) == 0;
        (void) posix_fadvise(fileno(fp), 0, 0, POSIX_FADV_DONTNEED);
#endif
        ok = std::fclose(fp) == 0 && ok;
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        }
        return ok;
    }

    // moves kept[i] to a new file of the spill directory, written by a thread of its own (room made by giving up
    // the least recently used files); false: not moved (off, too big, a picture in it). kept[i] is left empty
    // (its bytes no longer counted in kept_b) when true; the caller erases it either way.
    bool spill_move(size_t i) {
        kept_conv & c = kept[i];
        if (!spill_on() || !c.pics.empty() || c.hist.empty()) {
            return false;
        }
        const uint64_t need = c.bytes() + 64 + o.key.size() + c.pts.size() * 24;
        if (need > o.spill_bytes) {
            return false;
        }
        spill_reap();
        while (!spilled.empty() && spilled_b > o.spill_bytes - need) {
            size_t lru = 0;
            for (size_t k = 1; k < spilled.size(); ++k) {
                lru = spilled[k].used < spilled[lru].used ? k : lru;
            }
            say(fmt("maya-nemochonk: slots: gave up a conversation of %zu tokens on disk (%.1f MiB; the least "
                    "recently used)", spilled[lru].hist.size(), mib(spilled[lru].bytes)));
            spill_erase(lru);
        }
        static uint64_t n_file = 0;
        spilled_conv    s;
        s.hist      = c.hist;
        s.positions = kept_positions(c);
        s.used      = c.used;
        s.bytes     = need;
        s.file      = std::filesystem::u8path(o.spill_dir) / (spill_prefix() + std::to_string(++n_file) + ".bin");
        kept_b -= std::min(kept_b, c.bytes());
        c.unlock_mem();
        auto job  = std::make_shared<spill_job>();
        job->c    = std::move(c);
        job->file = s.file;
        job->key  = o.key;
        s.job     = job;
        try {
            s.done = std::async(std::launch::async, [job] {
                const auto t0 = std::chrono::steady_clock::now();
                job->ok = spill_write_file(job->c, job->file, job->key, job->out);
                job->c  = kept_conv();  // its RAM back at once
                job->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            });
        } catch (const std::exception &) {  // (no thread: written here)
            const auto t0 = std::chrono::steady_clock::now();
            job->ok = spill_write_file(job->c, job->file, job->key, job->out);
            job->c  = kept_conv();
            job->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::promise<void> pr;
            pr.set_value();
            s.done = pr.get_future();
        }
        spilled_b += s.bytes;
        spilled.push_back(std::move(s));
        return true;
    }

    // reads spilled[i] back as c (true), or says why not (false; the file is given up either way by the caller)
    bool spill_read(const spilled_conv & s, kept_conv & c) {
        if (s.job) {
            return false;  // (the caller waits for it first)
        }
        std::FILE * fp = std::fopen(s.file.c_str(), "rb");
        if (!fp) {
            say("maya-nemochonk: slots: could not open " + s.file.string());
            return false;
        }
        fast_hash h;
        bool      ok = true;
        auto      r  = [&](void * p, size_t n) {
            if (ok && n > 0) {
                ok = std::fread(p, 1, n, fp) == n;
                if (ok) {
                    h.add((const uint8_t *) p, n);
                }
            }
        };
        auto r64 = [&]() {
            uint64_t v = 0;
            r(&v, 8);
            return v;
        };
        const char * why = nullptr;
        char         mg[4] = {0, 0, 0, 0};
        uint32_t     ver   = 0;
        r(mg, 4);
        r(&ver, 4);
        if (!ok || std::memcmp(mg, SPILL_MAGIC, 4) != 0 || ver != SPILL_VERSION) {
            why = "not a spill file of this layout";
        }
        if (!why) {
            const uint64_t kl = r64();
            std::string    key(kl < 4096 ? (size_t) kl : 0, '\0');
            r(key.data(), key.size());
            if (!ok || kl >= 4096 || key != o.key) {
                why = "another engine's or settings'";
            }
        }
        if (!why) {
            const uint64_t nh = r64();
            if (!ok || nh != s.hist.size()) {
                why = "a history of a wrong length";
            } else {
                c.hist.resize((size_t) nh);
                r(c.hist.data(), c.hist.size() * sizeof(int32_t));
                if (ok && c.hist != s.hist) {
                    why = "another history";
                }
            }
        }
        if (!why) {
            const uint64_t sl = r64();
            if (!ok || sl > s.bytes) {
                why = "a state of a wrong length";
            } else {
                c.state.resize((size_t) sl);
                r(c.state.data(), c.state.size());
            }
        }
        if (!why) {
            const uint64_t np = r64();
            if (!ok || np != s.positions.size()) {
                why = "another number of restore points";
            }
            for (uint64_t k = 0; !why && k < np; ++k) {
                kept_point kp;
                kp.pos               = (int64_t) r64();
                kp.root              = r64() != 0;
                const uint64_t bl    = r64();
                if (!ok || bl > s.bytes || kp.pos <= 0 || kp.pos > (int64_t) c.hist.size()) {
                    why = "a restore point of a wrong length or position";
                    break;
                }
                kp.bytes.resize((size_t) bl);
                r(kp.bytes.data(), kp.bytes.size());
                c.pts.push_back(std::move(kp));
            }
        }
        if (!why) {
            const uint64_t want = h.value();
            uint64_t       hv   = 0;
            ok = ok && std::fread(&hv, 1, 8, fp) == 8;
            if (!ok || hv != want) {
                why = "damaged (its hash)";
            }
        }
        if (!why && !ok) {
            why = "cut short";
        }
#if defined(__linux__)
        (void) posix_fadvise(fileno(fp), 0, 0, POSIX_FADV_DONTNEED);
#endif
        std::fclose(fp);
        if (why) {
            say(std::string("maya-nemochonk: slots: a conversation on disk is not read: ") + why);
            c = kept_conv();
            return false;
        }
        c.used   = ++tick;
        c.pinned = false;
        return true;
    }

    // --- conversations set aside -------------------------------------------------------------------------------
    void kept_erase(size_t i) {
        kept_b -= std::min(kept_b, kept[i].bytes());
        kept[i].unlock_mem();
        kept.erase(kept.begin() + (ptrdiff_t) i);
    }

    // the limits: keep_max unpinned ones (and one pinned beyond), keep_bytes (one is kept even when it alone is
    // over); the least recently used given up first, the pinned ones last, never `newest`
    // (extra: more allowed, as when the file is read: save() writes the live conversation and a pinned one too)
    void kept_limit(size_t newest, size_t extra = 0) {
        const size_t cap = (size_t) std::max(0, o.keep_max) + extra;
        for (;;) {
            size_t unpinned = 0;
            for (const kept_conv & c : kept) {
                unpinned += c.pinned ? 0 : 1;
            }
            const bool too_many = unpinned > cap || kept.size() > cap + 1;
            const bool too_big  = kept_b > o.keep_bytes && kept.size() > 1;
            if (!too_many && !too_big) {
                return;
            }
            size_t lru = SIZE_MAX;
            for (int pass = 0; pass < 2 && lru == SIZE_MAX; ++pass) {
                for (size_t i = 0; i < kept.size(); ++i) {
                    if (i == newest || (pass == 0 && kept[i].pinned)) {
                        continue;
                    }
                    if (lru == SIZE_MAX || kept[i].used < kept[lru].used) {
                        lru = i;
                    }
                }
            }
            if (lru == SIZE_MAX) {
                if (newest < kept.size() && kept.size() == 1 && too_many) {
                    kept_erase(newest);  // (keep_max 0 and not pinned)
                }
                return;
            }
            const size_t   lru_tok = kept[lru].hist.size();
            const uint64_t lru_b   = kept[lru].bytes();
            if (spill_move(lru)) {
                say(fmt("maya-nemochonk: slots: moving a kept conversation of %zu tokens (%.1f MiB; the least "
                        "recently used) to disk", lru_tok, mib(lru_b)));
            } else {
                say(fmt("maya-nemochonk: slots: gave up a kept conversation of %zu tokens (%.1f MiB; the least "
                        "recently used)", kept[lru].hist.size(), mib(kept[lru].bytes())));
            }
            kept_erase(lru);
            if (newest != SIZE_MAX && lru < newest) {
                --newest;
            }
        }
    }

    // Sets the live conversation aside as bytes. move: the live sequence is emptied (its points freed); else a copy
    // is kept and the live one goes on as it is.
    void set_aside(bool move) {
        if (live.empty() || seq < 0 || (steer_key != 0 && !o.keep_steered)) {  // (a steered conversation: only
            return;                                                          //  with keep_steered, in RAM)
        }
        kept_conv c;
        const auto t_aside0   = std::chrono::steady_clock::now();
        double     t_state_ms = 0.0;
        try {
            c.hist = live;
            c.pics = filter_pics_before(live_pics, (int64_t) live.size());
            be.seq_write(seq, c.state);
            t_state_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_aside0).count();
            for (const point & p : pts) {
                kept_point k;
                k.pos  = p.pos;
                k.root = p.root;
                if (move) {
                    be.rp_write_free(p.id, k.bytes);  // the live points go anyway: their bytes move, no copy
                } else {
                    be.rp_write(p.id, k.bytes);
                }
                c.pts.push_back(std::move(k));
            }
            if (move) {
                pts.clear();
                pts_bytes = 0;
            }
        } catch (const std::exception & e) {
            say(std::string("maya-nemochonk: slots: could not set a conversation aside: ") + e.what());
            if (move) {
                drop();
            }
            return;
        }
        c.used   = ++tick;
        c.pinned = pinned;
        say(fmt("maya-nemochonk: slots: set aside a conversation of %zu tokens (%.1f MiB, %zu restore points%s) in %.0f ms "
                "(state %.0f ms)",
                c.hist.size(), mib(c.bytes()), c.pts.size(), c.pinned ? ", kept for its next turn" : "",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_aside0).count(),
                t_state_ms));
        kept_b += c.bytes();
        if (o.keep_lock) { c.lock_mem(); }
        kept.push_back(std::move(c));
        kept_limit(kept.size() - 1);
        if (move) {
            free_all_points();
            be.seq_clear(seq);
            live.clear();
            live_pics.clear();
            pinned = false;
        }
    }

    // The live sequence becomes c (taken out of the list by the caller, or a copy of a kept one that stays kept:
    // copy, said in the log). Throws after cleaning up: the live
    // sequence is then empty.
    void take_back(kept_conv & c, bool copy = false) {
        const auto t_back0 = std::chrono::steady_clock::now();
        free_all_points();
        try {
            be.seq_read(get_seq(), c.state.data(), c.state.size());
            if (be.seq_len(seq) != (int64_t) c.hist.size()) {
                throw error(fmt("it holds %lld inputs, its history %zu", (long long) be.seq_len(seq), c.hist.size()));
            }
            live = c.hist;
            live_pics = filter_pics_before(c.pics, (int64_t) live.size());
            if (!copy) {
                c.unlock_mem();  // its point bytes may move into the backend below
            }
            for (kept_point & k : c.pts) {
                const restore_point rp = copy ? be.rp_read(k.bytes.data(), k.bytes.size())
                                              : be.rp_read_take(std::move(k.bytes));
                if (rp.pos > (int64_t) live.size()) {
                    be.rp_free(rp.id);
                    throw error("a restore point past its conversation");
                }
                add_point(rp, k.root);
            }
        } catch (...) {
            free_all_points();
            live.clear();
            live_pics.clear();
            try {
                be.seq_clear(seq);
            } catch (...) {
            }
            throw;
        }
        pinned = false;
        say(fmt("maya-nemochonk: slots: took back a conversation of %zu tokens (%zu restore points%s) in %.0f ms",
                live.size(), pts.size(), copy ? ", a copy: it stays kept" : "",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_back0).count()));
    }

    // --- the prompt path ---------------------------------------------------------------------------------------
    int64_t prepare(const std::vector<int32_t> & ids, const convo_marks & mk, std::vector<int64_t> & snap_at,
                    bool cold, const std::vector<picture_mark> & pics) {
        snap_at.clear();
        plan_roots.clear();
        plan_prot.clear();
        written_n = 0;
        get_seq();
        spill_reap();
        for (point & p : pts) {
            p.prot = false;  // (the last prompt's; plan() marks this one's)
        }
        const int64_t n = (int64_t) ids.size();

        int64_t at_live = -1;
        int64_t r_live  = cold ? 0 : reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));

        // a kept conversation that goes further (never for a cold request: every prompt is read from token 0)
        size_t  best   = SIZE_MAX;
        int64_t r_best = r_live;
        if (io && !cold) {
            for (size_t i = 0; i < kept.size(); ++i) {
                int64_t       at = -1;
                const int64_t r  = reach(kept[i].hist, kept_positions(kept[i]), ids, &at,
                                         picture_reuse_cap(kept[i].pics, pics));
                if (r > r_best || (r == r_best && best != SIZE_MAX && r > 0 && kept[i].used > kept[best].used)) {
                    best   = i;
                    r_best = r;
                }
            }
            // one on disk that goes further still: read back into the kept list (its file deleted), then taken
            // back from there as a kept one would be
            size_t  sbest = SIZE_MAX;
            int64_t r_s   = r_best;
            for (size_t i = 0; i < spilled.size(); ++i) {
                int64_t       at = -1;
                const int64_t r  = reach(spilled[i].hist, spilled[i].positions, ids, &at,
                                         picture_reuse_cap(std::vector<picture_mark>(), pics));
                if (r > r_s) {
                    sbest = i;
                    r_s   = r;
                }
            }
            if (sbest != SIZE_MAX) {
                const auto t_rd0 = std::chrono::steady_clock::now();
                kept_conv  c;
                const bool got = spill_wait(sbest) && spill_read(spilled[sbest], c);
                const uint64_t fb = spilled[sbest].bytes;
                spill_erase(sbest);
                if (got) {
                    say(fmt("maya-nemochonk: slots: read a conversation of %zu tokens (%.1f MiB) from disk in %.0f ms",
                            c.hist.size(), mib(fb),
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rd0)
                                .count()));
                    kept_b += c.bytes();
                    kept.push_back(std::move(c));
                    best   = kept.size() - 1;
                    r_best = r_s;
                }
            }
        }
        const bool keep_on = io && (o.keep_max > 0 || pinned);
        if (best != SIZE_MAX) {
            // a kept conversation this prompt cuts by keep_min inputs or more (it shares only a start with it, as
            // conversations that share a system prompt do) is taken back as a copy with keep_shared_copy: it stays
            // kept for its own next turn instead of being overwritten by this one
            const bool copy = o.keep_shared_copy && (int64_t) kept[best].hist.size() - r_best >= o.keep_min;
            // out of the list while the live one is set aside; a copy goes back in after it was read (take_back
            // copies the bytes into the backend), so it is never copied as a whole
            kept_conv c = std::move(kept[best]);
            kept_b -= std::min(kept_b, c.bytes());
            kept.erase(kept.begin() + (ptrdiff_t) best);
            if (keep_on && ((int64_t) live.size() >= o.keep_min || pinned)) {
                set_aside(true);
            } else {
                free_all_points();
                be.seq_clear(seq);
                live.clear();
                live_pics.clear();
                pinned = false;
            }
            try {
                take_back(c, copy);
            } catch (const std::exception & e) {
                say(std::string("maya-nemochonk: slots: a kept conversation was refused (read from 0): ") + e.what());
            }
            if (copy) {
                kept_b += c.bytes();
                if (o.keep_lock) { c.lock_mem(); }  // (read from disk: not locked yet)
                kept.push_back(std::move(c));
            } else {
                c.unlock_mem();
            }
            r_live = reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));
            kept_limit(SIZE_MAX);  // (the file's reading may have kept more)
        } else {
            int64_t root_at = 0;
            for (const point & p : pts) {
                root_at = p.root ? std::max(root_at, p.pos) : root_at;
            }
            if (pinned && r_live > root_at) {
                pinned = false;  // PAUSE keep's follow-up: it goes on past the root (a prompt that only shares the
                                 // root is another conversation, and the pinned one is set aside below)
            }
            if (keep_on && r_live < (int64_t) live.size() &&
                (pinned || ((int64_t) live.size() - r_live >= o.keep_min && o.keep_max > 0))) {
                set_aside(r_live == 0);  // a copy, unless nothing of it is reused
                pinned = false;          // (the copy holds the pin)
                r_live = reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));
            }
        }

        // bring the live sequence there
        if (at_live >= 0) {
            for (point & p : pts) {
                if (p.pos == at_live) {
                    be.seq_restore(seq, p.id);
                    p.used = ++tick;
                    break;
                }
            }
            live.resize((size_t) at_live);
            free_above(at_live);
        } else if (r_live == 0 && !live.empty()) {
            be.seq_clear(seq);
            live.clear();
            live_pics.clear();
            free_all_points();
        } else if (live.empty()) {
            free_all_points();
        }
        const int64_t reused = (int64_t) live.size();
        live_pics            = filter_pics_before(live_pics, reused);
        pending_pics         = pics;

        // len - 1, when the live state ends right there
        bool have = false;
        for (const point & p : pts) {
            have = have || p.pos == reused;
        }
        if (reused > 0 && reused == n - 1 && !have) {
            take_here(false, true);
        }
        plan(ids, mk, reused, snap_at);
        return reused;
    }

    void plan(const std::vector<int32_t> & ids, const convo_marks & mk, int64_t from, std::vector<int64_t> & at) {
        at.clear();
        if (!points_on()) {
            return;
        }
        const int64_t                         n = (int64_t) ids.size();
        std::vector<std::pair<int64_t, bool>> cand;
        auto want = [&](int64_t p, bool root) {
            if (p <= from || p > n - 1 || p <= 0) {
                return;
            }
            for (auto & c : cand) {
                if (c.first == p) {
                    c.second = c.second || root;
                    return;
                }
            }
            cand.emplace_back(p, root);
        };
        want(n - 1, false);
        int64_t second = -1, last = -1, seen = 0;
        if (o.turn_id >= 0) {
            for (int64_t i = 0; i < n; ++i) {
                if (ids[(size_t) i] == o.turn_id) {
                    if (++seen == 2) {
                        second = i;
                    }
                    last = i;
                }
            }
        }
        want(mk.shared > 0 ? mk.shared : second, true);
        want(last, false);
        for (point & p : pts) {  // the points the next turn goes on from: given up after the others (written ones too)
            p.prot = p.prot || p.pos == n - 1 || (last > 0 && p.pos == last);
        }
        for (int32_t m : mk.marks) {
            want(m, false);
        }
        if (mk.tail > 0) {
            want(mk.tail, false);  // (the server's tail=<pos>: a position of this prompt, as marks and shared are)
        }
        if (o.every > 0 && n >= 2) {
            int64_t p = ((n - 2) / o.every) * o.every;
            for (int k = 0; p > from && k < o.points_max; p -= o.every, ++k) {
                want(p, false);
            }
        }
        // within the budget, in that order of priority
        uint64_t total = 0;
        for (const auto & c : cand) {
            if ((int64_t) at.size() >= o.points_max) {
                break;
            }
            const uint64_t b = cost_at(c.first);
            if (b > o.points_bytes || total > o.points_bytes - b) {
                continue;
            }
            total += b;
            at.push_back(c.first);
            if (c.second) {
                plan_roots.push_back(c.first);
            }
            if (c.first == n - 1 || c.first == last) {
                plan_prot.push_back(c.first);
            }
        }
        std::sort(at.begin(), at.end());
        if (!at.empty() && !make_room(at.size(), total)) {
            at.clear();  // (cannot happen: the plan fits an empty budget)
            plan_roots.clear();
            plan_prot.clear();
        }
    }

    void read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done, const std::vector<restore_point> & rps) {
        live.insert(live.end(), ids.begin() + (ptrdiff_t) from, ids.begin() + (ptrdiff_t) (from + n_done));
        live_pics = filter_pics_before(pending_pics, (int64_t) live.size());
        for (size_t i = 0; i < rps.size(); ++i) {
            const bool root = std::find(plan_roots.begin(), plan_roots.end(), rps[i].pos) != plan_roots.end();
            const bool prot = std::find(plan_prot.begin(), plan_prot.end(), rps[i].pos) != plan_prot.end();
            try {
                add_point(rps[i], root, prot);
            } catch (...) {
                for (size_t k = i + 1; k < rps.size(); ++k) {
                    be.rp_free(rps[k].id);
                }
                throw;
            }
        }
        plan_roots.clear();
        plan_prot.clear();
    }

    void written(int32_t tok) {
        live.push_back(tok);
        ++written_n;
        if (o.written_every > 0 && written_n % o.written_every == 0) {
            take_here(false, false, 1);  // gives up only points that are neither root nor the prompt's len - 1 or
                                         // last turn: a long answer keeps where the next turn goes on from
        }
    }

    void drop() {
        live.clear();
        live_pics.clear();
        pending_pics.clear();
        pinned = false;
        free_all_points();
        if (seq >= 0) {
            try {
                be.seq_clear(seq);
            } catch (...) {
                try {
                    be.seq_free(seq);
                } catch (...) {
                }
                seq = -1;  // a new one on the next request
            }
        }
    }

    // --- the file ----------------------------------------------------------------------------------------------
    std::filesystem::path path() const { return std::filesystem::u8path(o.file); }

    static void put_conv(std::vector<uint8_t> & body, const kept_conv & c) {
        put_u64(body, c.used);
        put_u8(body, c.pinned ? 1 : 0);
        put_u64(body, (uint64_t) c.hist.size());
        for (int32_t t : c.hist) {
            put_u32(body, (uint32_t) t);
        }
        put_bytes(body, c.state);
        put_u32(body, (uint32_t) c.pts.size());
        for (const kept_point & k : c.pts) {
            put_u64(body, (uint64_t) k.pos);
            put_u8(body, k.root ? 1 : 0);
            put_bytes(body, k.bytes);
        }
    }

    void save() {
        if (o.file.empty() || !io) {
            return;
        }
        if (steer_key != 0) {  // (a steered conversation is not written: its setting is not recorded in the file)
            say("maya-nemochonk: slots: the conversation is steered: nothing is written to the file");
            return;
        }
        std::vector<kept_conv> all;
        if (!live.empty() && seq >= 0 && live_pics.empty()) {
            kept_conv c;
            try {
                c.hist = live;
                be.seq_write(seq, c.state);
                for (const point & p : pts) {
                    kept_point k;
                    k.pos  = p.pos;
                    k.root = p.root;
                    be.rp_write(p.id, k.bytes);
                    c.pts.push_back(std::move(k));
                }
                c.used   = ++tick;
                c.pinned = pinned;  // (PAUSE keep's pin, as the record says; a reader ignores it)
                all.push_back(std::move(c));
            } catch (const std::exception & e) {
                say(std::string("maya-nemochonk: slots: the live conversation could not be written: ") + e.what());
            }
        }
        std::vector<size_t> order;
        for (size_t i = 0; i < kept.size(); ++i) {
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return kept[a].used > kept[b].used; });

        std::vector<uint8_t> head;
        head.insert(head.end(), FILE_MAGIC, FILE_MAGIC + 4);
        put_u32(head, FILE_VERSION);
        put_u32(head, (uint32_t) o.key.size());
        head.insert(head.end(), o.key.begin(), o.key.end());

        std::vector<std::vector<uint8_t>> recs;
        uint64_t                          total = head.size() + 8;
        size_t                            n_tok = 0;
        auto                              add   = [&](const kept_conv & c) {
            std::vector<uint8_t> body;
            put_conv(body, c);
            std::vector<uint8_t> r;
            put_u64(r, (uint64_t) body.size());
            put_u32(r, crc32_of(body.data(), body.size()));
            r.insert(r.end(), body.begin(), body.end());
            if (r.size() > o.file_bytes || total > o.file_bytes - r.size()) {
                say(fmt("maya-nemochonk: slots: a conversation of %zu tokens (%.1f MiB) is not written: the file "
                                                   "would be over its %.0f MiB",
                                                   c.hist.size(), mib(r.size()), mib(o.file_bytes)));
                return;
            }
            total += r.size();
            n_tok += c.hist.size();
            recs.push_back(std::move(r));
        };
        for (const kept_conv & c : all) {
            add(c);
        }
        for (size_t i : order) {
            if (kept[i].pics.empty()) {
                add(kept[i]);
            }
        }
        put_u32(head, (uint32_t) recs.size());
        put_u32(head, crc32_of(head.data(), head.size()));

        const std::filesystem::path p   = path();
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::error_code ec;
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write((const char *) head.data(), (std::streamsize) head.size());
            for (const auto & r : recs) {
                f.write((const char *) r.data(), (std::streamsize) r.size());
            }
            f.flush();
            if (!f) {
                f.close();
                std::filesystem::remove(tmp, ec);
                say("maya-nemochonk: slots: could not write " + o.file + " (kept conversations not saved)");
                return;
            }
        }
        std::filesystem::rename(tmp, p, ec);
        if (ec) {
            std::error_code ec2;
            std::filesystem::remove(tmp, ec2);
            say("maya-nemochonk: slots: could not rename the kept conversations' file to " + o.file + ": " +
                ec.message());
            return;
        }
        say(fmt("maya-nemochonk: slots: wrote %zu conversation%s (%zu tokens, %.1f MiB) to ", recs.size(),
                recs.size() == 1 ? "" : "s", n_tok, mib(total)) +
            o.file);
    }

    void load() {
        if (o.file.empty() || !io) {
            return;
        }
        const std::filesystem::path p = path();
        std::error_code             ec;
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::filesystem::remove(tmp, ec);  // a save cut short (the engine was killed while writing)
        if (!std::filesystem::exists(p, ec)) {
            return;
        }
        const uintmax_t size = std::filesystem::file_size(p, ec);
        if (ec || size > o.file_bytes || size > (uintmax_t) SIZE_MAX / 2) {
            say("maya-nemochonk: slots: " + o.file + " is not read (its size is unknown or over the cap)");
            return;
        }
        std::vector<uint8_t> buf((size_t) size);
        {
            std::ifstream f(p, std::ios::binary);
            f.read((char *) buf.data(), (std::streamsize) buf.size());
            if (!f) {
                say("maya-nemochonk: slots: could not read " + o.file);
                return;
            }
        }
        reader   r{buf.data(), buf.size()};
        uint32_t n_rec = 0;
        try {
            const uint8_t * magic = r.take(4);
            if (std::memcmp(magic, FILE_MAGIC, 4) != 0) {
                throw error("not a kept conversations' file");
            }
            if (r.u32() != FILE_VERSION) {
                throw error("another version of the layout");
            }
            const uint32_t kl  = r.u32();
            const uint8_t * kp = r.take(kl);
            n_rec              = r.u32();
            const size_t   hn  = (size_t) (r.p - buf.data());
            if (r.u32() != crc32_of(buf.data(), hn)) {
                throw error("its header is damaged");
            }
            if (std::string((const char *) kp, kl) != o.key) {
                throw error("another model's, engine's or settings'");
            }
        } catch (const std::exception & e) {
            say("maya-nemochonk: slots: " + o.file + " is not read: " + e.what());
            return;
        }
        size_t taken = 0, refused = 0;
        for (uint32_t i = 0; i < n_rec && r.left > 0; ++i) {
            kept_conv       c;
            uint64_t        len = 0;
            uint32_t        crc = 0;
            const uint8_t * b   = nullptr;
            try {
                len = r.u64();
                crc = r.u32();
                b   = r.take(len);
            } catch (const std::exception &) {
                ++refused;
                say(fmt("maya-nemochonk: slots: ") + o.file + " is cut short: its other conversations are not read");
                break;
            }
            try {
                if (crc32_of(b, (size_t) len) != crc) {
                    throw error("damaged (CRC-32)");
                }
                reader q{b, (size_t) len};
                q.u64();
                q.u8();
                const uint64_t nh = q.u64();
                if (nh == 0 || nh > (uint64_t) q.left / 4) {
                    throw error("a history of a wrong length");
                }
                c.hist.resize((size_t) nh);
                for (auto & t : c.hist) {
                    t = (int32_t) q.u32();
                }
                const uint64_t sl = q.u64();
                const uint8_t * s = q.take(sl);
                c.state.assign(s, s + sl);
                const uint32_t np = q.u32();
                if (np > (uint32_t) std::max(0, o.points_max) + 64u) {
                    throw error("too many restore points");
                }
                for (uint32_t k = 0; k < np; ++k) {
                    kept_point kp;
                    kp.pos = (int64_t) q.u64();
                    kp.root = q.u8() != 0;
                    const uint64_t bl = q.u64();
                    const uint8_t * bb = q.take(bl);
                    kp.bytes.assign(bb, bb + bl);
                    if (kp.pos <= 0 || kp.pos > (int64_t) nh) {
                        throw error("a restore point past its conversation");
                    }
                    c.pts.push_back(std::move(kp));
                }
                if (q.left != 0) {
                    throw error("bytes past its end");
                }
                // what the backend says of the bytes (it checks the model, the geometry and every length)
                be.seq_read(get_seq(), c.state.data(), c.state.size());
                const int64_t got = be.seq_len(seq);
                be.seq_clear(seq);
                if (got != (int64_t) nh) {
                    throw error("its state and its history differ in length");
                }
                for (const kept_point & k : c.pts) {
                    const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
                    be.rp_free(rp.id);
                    if (rp.pos != k.pos) {
                        throw error("a restore point at another position");
                    }
                }
            } catch (const std::exception & e) {
                ++refused;
                say(fmt("maya-nemochonk: slots: conversation %u of ", i + 1) + o.file + " is not read: " + e.what());
                continue;
            }
            c.used   = (uint64_t) (n_rec - i);
            c.pinned = false;
            kept_b += c.bytes();
            if (o.keep_lock) { c.lock_mem(); }
            kept.push_back(std::move(c));
            ++taken;
        }
        tick = std::max<uint64_t>(tick, n_rec);
        kept_limit(SIZE_MAX, 2);  // all save() wrote: the live conversation, keep_max kept ones and a pinned one
        live.clear();
        say(fmt("maya-nemochonk: slots: read %zu conversation%s from ", taken, taken == 1 ? "" : "s") + o.file +
            (refused ? fmt(" (%zu refused)", refused) : std::string()));
    }
};

convo::convo(backend & be, const convo_options & o, log_fn log) : p_(new impl(be, o, std::move(log))) {}

convo::~convo() {
    try {
        p_->free_all_points();
        if (p_->seq >= 0) {
            p_->be.seq_free(p_->seq);
        }
    } catch (...) {
    }
}

const std::vector<int32_t> & convo::live() const {
    return p_->live;
}

int32_t convo::seq() {
    return p_->get_seq();
}

int64_t convo::prepare(const std::vector<int32_t> & ids, const convo_marks & m, std::vector<int64_t> & snap_at,
                       bool cold, const std::vector<picture_mark> & pics) {
    return p_->prepare(ids, m, snap_at, cold, pics);
}

void convo::read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done,
                 const std::vector<restore_point> & rps) {
    p_->read(ids, from, n_done, rps);
}

void convo::written(int32_t tok) {
    p_->written(tok);
}

void convo::set_steer(uint32_t key) {
    impl & P = *p_;
    if (!P.steer_seen) {
        P.steer_seen = true;
        P.steer_key  = key;
        if (key != 0 && (!P.kept.empty() || !P.spilled.empty())) {  // (the file keeps no record of a setting)
            while (!P.kept.empty()) {
                P.kept_erase(P.kept.size() - 1);
            }
            P.spill_clear();
            P.say("maya-nemochonk: slots: a steered request: the conversations read from the file are given up");
        }
        return;
    }
    if (key == P.steer_key) {
        return;
    }
    const size_t n = P.kept.size() + P.spilled.size();
    P.steer_key    = key;
    P.drop();
    while (!P.kept.empty()) {
        P.kept_erase(P.kept.size() - 1);
    }
    P.spill_clear();
    if (n > 0) {
        P.say("maya-nemochonk: slots: the steering setting changed: gave up " + std::to_string(n) +
              " kept conversation(s) and the live one");
    }
}

void convo::keep() {
    p_->pinned = !p_->live.empty();
}

void convo::drop() {
    p_->drop();
}

void convo::load() {
    try {
        p_->load();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-nemochonk: slots: the file was not read: ") + e.what());
    }
}

void convo::save() {
    try {
        p_->save();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-nemochonk: slots: the file was not written: ") + e.what());
    }
}

size_t convo::kept() const {
    return p_->kept.size();
}

uint64_t convo::kept_bytes() const {
    return p_->kept_b;
}

std::vector<int64_t> convo::point_positions() const {
    std::vector<int64_t> v = p_->live_positions();
    std::sort(v.begin(), v.end());
    return v;
}

uint64_t convo::point_bytes() const {
    return p_->pts_bytes;
}

}  // namespace nc
