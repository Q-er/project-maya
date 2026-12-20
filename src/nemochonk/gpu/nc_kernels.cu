// Project Maya - nemochonk
//
// gpu/nc_kernels.cu - NemoChonk's own kernels (gpu/nc_kernels.h), HIP. Plain and correct first: one work-group per
// row or head, FP32 throughout.

#include "nc_kernels.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "q4k_decode.h"  // maya-qwen4moe's block decoders (q4d<TYPE>)
#include "q4k_gemvf.h"   // and its fast GEMV's MoE pass (q4a_moevf), for the down products

// maya-qwen4moe's launchers (gpu/q4g_gemvf.cu)
void q4g_quant_fast(hipStream_t s, const q4a_mm & a, int prec);
void q4g_moevf_down(hipStream_t s, const q4a_moevf & a, int prec);
bool q4g_moevf_supported(uint32_t type, uint64_t row_bytes);

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nc {
namespace gpu {
namespace {

#define NC_CHECK(x)                                                                                    \
    do {                                                                                               \
        const hipError_t e_ = (x);                                                                     \
        if (e_ != hipSuccess) {                                                                        \
            throw std::runtime_error(std::string("nemochonk gpu: ") + #x + ": " + hipGetErrorString(e_)); \
        }                                                                                              \
    } while (0)

#define NC_LAUNCH(kern, grid, block, ...)                                                                \
    do {                                                                                                 \
        hipLaunchKernelGGL(kern, grid, block, 0, (hipStream_t) st, __VA_ARGS__);                         \
        NC_CHECK(hipGetLastError());                                                                     \
    } while (0)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        v += __shfl_xor(v, o);
    }
    return v;
}

// a block-wide sum (blockDim.x a multiple of warpSize, at most 1024); every thread gets it
__device__ float block_sum(float v) {
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) {
        part[w] = v;
    }
    __syncthreads();
    if (w == 0) {
        float s = lane < nw ? part[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_xor(s, o, 32);
        }
        if (lane == 0) {
            part[0] = s;
        }
    }
    __syncthreads();
    const float r = part[0];
    __syncthreads();
    return r;
}

// a block-wide sum of two floats in one barrier pair (called once per kernel)
__device__ void block_sum2(float v1, float v2, float & out1, float & out2) {
    __shared__ float p1[32], p2[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v1 = warp_sum(v1);
    v2 = warp_sum(v2);
    if (lane == 0) {
        p1[w] = v1;
        p2[w] = v2;
    }
    __syncthreads();
    if (w == 0) {
        float s1 = lane < nw ? p1[lane] : 0.0f;
        float s2 = lane < nw ? p2[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            s1 += __shfl_xor(s1, o, 32);
            s2 += __shfl_xor(s2, o, 32);
        }
        if (lane == 0) {
            p1[0] = s1;
            p2[0] = s2;
        }
    }
    __syncthreads();
    out1 = p1[0];
    out2 = p2[0];
}

__device__ __forceinline__ int wave_id() {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
#else
    return threadIdx.x / warpSize;
#endif
}

struct __attribute__((packed)) nc_u32x4 { uint32_t x, y, z, w; };
struct __attribute__((packed)) nc_u32x2 { uint32_t x, y; };
struct __attribute__((packed)) nc_u16   { uint16_t x; };
using nc_v4u32 = uint32_t __attribute__((ext_vector_type(4)));
#if defined(__HIP_DEVICE_COMPILE__)
using nc_gptr_u8  = const uint8_t __attribute__((address_space(1))) *;
using nc_gptr_u4  = const nc_u32x4 __attribute__((address_space(1))) *;
using nc_gptr_u2  = const nc_u32x2 __attribute__((address_space(1))) *;
using nc_gptr_u16 = const nc_u16 __attribute__((address_space(1))) *;
using nc_gptr_v4  = const nc_v4u32 __attribute__((address_space(1))) *;
using nc_gptr_v4w = nc_v4u32 __attribute__((address_space(1))) *;
#else
using nc_gptr_u8  = const uint8_t *;
using nc_gptr_u4  = const nc_u32x4 *;
using nc_gptr_u2  = const nc_u32x2 *;
using nc_gptr_u16 = const nc_u16 *;
using nc_gptr_v4  = const nc_v4u32 *;
using nc_gptr_v4w = nc_v4u32 *;
#endif
__device__ __forceinline__ nc_u32x4 nc_ld_u4(nc_gptr_u8 p)  { nc_u32x4 v = *(nc_gptr_u4) p; return v; }
__device__ __forceinline__ nc_u32x2 nc_ld_u2(nc_gptr_u8 p)  { nc_u32x2 v = *(nc_gptr_u2) p; return v; }
__device__ __forceinline__ uint16_t nc_ld_u16(nc_gptr_u8 p) { nc_u16 v = *(nc_gptr_u16) p; return v.x; }

__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---- hyper-connections (128-bit float4 vectorized for E % 4 == 0 && E <= 4096)

__device__ __forceinline__ float4 f4_fma(float a, float4 b, float4 c) {
    return make_float4(fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w));
}
__device__ __forceinline__ float f4_ss(float4 a) {
    return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
}
__device__ __forceinline__ float4 f4_norm_mul(float4 a, float k, float4 n) {
    return make_float4(a.x * k * n.x, a.y * k * n.y, a.z * k * n.z, a.w * k * n.w);
}

__global__ void __launch_bounds__(256) k_hc_read(const float * S, int hc, int E, const float * w, const float * norm,
                                                 float eps, float * x) {
    const int t = blockIdx.x;
    const float * s = S + (size_t) t * hc * E;
    float * xo = x + (size_t) t * E;
    if ((E & 3) == 0 && E <= 4096 && (hc == 1 || hc == 3)) {
        const int E4 = E >> 2;
        const float4 * s4 = (const float4 *) s;
        const float4 * n4 = (const float4 *) norm;
        float4 * xo4 = (float4 *) xo;
        const float w0 = w[0];
        const float w1 = hc == 3 ? w[1] : 0.0f;
        const float w2 = hc == 3 ? w[2] : 0.0f;
        float4 reg[4];
        float ss = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = threadIdx.x + (it << 8);
            if (e < E4) {
                float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                a = f4_fma(w0, s4[e], a);
                if (hc == 3) {
                    a = f4_fma(w1, s4[E4 + e], a);
                    a = f4_fma(w2, s4[2 * E4 + e], a);
                }
                reg[it] = a;
                ss += f4_ss(a);
            }
        }
        const float k = rsqrtf(block_sum(ss) / (float) E + eps);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = threadIdx.x + (it << 8);
            if (e < E4) {
                xo4[e] = f4_norm_mul(reg[it], k, n4[e]);
            }
        }
        return;
    }
    float ss = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < hc; ++k) a += w[k] * s[k * E + e];
        xo[e] = a;
        ss += a * a;
    }
    const float k = rsqrtf(block_sum(ss) / (float) E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        xo[e] = xo[e] * k * norm[e];
    }
}

__global__ void __launch_bounds__(256) k_hc_read2(const float * S, int hc, int E, const float * w1, const float * norm1,
                                                  float * x1, const float * w2, const float * norm2, float * x2,
                                                  float eps) {
    const int t = blockIdx.x;
    const float * s = S + (size_t) t * hc * E;
    float * xo1 = x1 + (size_t) t * E;
    float * xo2 = x2 + (size_t) t * E;
    if ((E & 3) == 0 && E <= 4096 && (hc == 1 || hc == 3)) {
        const int E4 = E >> 2;
        const float4 * s4 = (const float4 *) s;
        const float4 * n14 = (const float4 *) norm1;
        const float4 * n24 = (const float4 *) norm2;
        float4 * o14 = (float4 *) xo1;
        float4 * o24 = (float4 *) xo2;
        const float a0 = w1[0], a1 = hc == 3 ? w1[1] : 0.0f, a2 = hc == 3 ? w1[2] : 0.0f;
        const float b0 = w2[0], b1 = hc == 3 ? w2[1] : 0.0f, b2 = hc == 3 ? w2[2] : 0.0f;
        float4 r1[4], r2[4];
        float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = threadIdx.x + (it << 8);
            if (e < E4) {
                const float4 sv0 = s4[e];
                float4 v1 = make_float4(a0 * sv0.x, a0 * sv0.y, a0 * sv0.z, a0 * sv0.w);
                float4 v2 = make_float4(b0 * sv0.x, b0 * sv0.y, b0 * sv0.z, b0 * sv0.w);
                if (hc == 3) {
                    const float4 sv1 = s4[E4 + e];
                    const float4 sv2 = s4[2 * E4 + e];
                    v1 = f4_fma(a1, sv1, v1); v1 = f4_fma(a2, sv2, v1);
                    v2 = f4_fma(b1, sv1, v2); v2 = f4_fma(b2, sv2, v2);
                }
                r1[it] = v1;
                r2[it] = v2;
                ss1 += f4_ss(v1);
                ss2 += f4_ss(v2);
            }
        }
        float tot1 = 0.0f, tot2 = 0.0f;
        block_sum2(ss1, ss2, tot1, tot2);
        const float k1 = rsqrtf(tot1 / (float) E + eps);
        const float k2 = rsqrtf(tot2 / (float) E + eps);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = threadIdx.x + (it << 8);
            if (e < E4) {
                o14[e] = f4_norm_mul(r1[it], k1, n14[e]);
                o24[e] = f4_norm_mul(r2[it], k2, n24[e]);
            }
        }
        return;
    }
    float ss1 = 0.0f, ss2 = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float a1 = 0.0f, a2 = 0.0f;
        for (int k = 0; k < hc; ++k) {
            const float sv = s[k * E + e];
            a1 += w1[k] * sv;
            a2 += w2[k] * sv;
        }
        xo1[e] = a1;
        xo2[e] = a2;
        ss1 += a1 * a1;
        ss2 += a2 * a2;
    }
    float tot1 = 0.0f, tot2 = 0.0f;
    block_sum2(ss1, ss2, tot1, tot2);
    const float k1 = rsqrtf(tot1 / (float) E + eps);
    const float k2 = rsqrtf(tot2 / (float) E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        xo1[e] = xo1[e] * k1 * norm1[e];
        xo2[e] = xo2[e] * k2 * norm2[e];
    }
}

__global__ void __launch_bounds__(256) k_hc_write_read(float * S, int hc, int E, const float * mix, const float * ww,
                                                       const float * u, const float * wr, const float * norm, float eps,
                                                       float * x) {
    const int t = blockIdx.x;
    float * s = S + (size_t) t * hc * E;
    const float * ut = u + (size_t) t * E;
    float * xo = x + (size_t) t * E;
    if ((E & 3) == 0 && E <= 4096 && (hc == 1 || hc == 3)) {
        const int E4 = E >> 2;
        float4 * s4 = (float4 *) s;
        const float4 * u4 = (const float4 *) ut;
        const float4 * n4 = (const float4 *) norm;
        float4 * xo4 = (float4 *) xo;
        float4 reg[4];
        float ss = 0.0f;
        if (hc == 1) {
            const float m00 = mix[0], ww0 = ww[0], wr0 = wr[0];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int e = threadIdx.x + (it << 8);
                if (e < E4) {
                    const float4 uv = u4[e];
                    float4 ns = make_float4(ww0 * uv.x, ww0 * uv.y, ww0 * uv.z, ww0 * uv.w);
                    ns = f4_fma(m00, s4[e], ns);
                    s4[e] = ns;
                    const float4 a = make_float4(wr0 * ns.x, wr0 * ns.y, wr0 * ns.z, wr0 * ns.w);
                    reg[it] = a;
                    ss += f4_ss(a);
                }
            }
        } else {
            const float m00 = mix[0], m10 = mix[1], m20 = mix[2];
            const float m01 = mix[3], m11 = mix[4], m21 = mix[5];
            const float m02 = mix[6], m12 = mix[7], m22 = mix[8];
            const float ww0 = ww[0], ww1 = ww[1], ww2 = ww[2];
            const float wr0 = wr[0], wr1 = wr[1], wr2 = wr[2];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int e = threadIdx.x + (it << 8);
                if (e < E4) {
                    const float4 o0 = s4[e], o1 = s4[E4 + e], o2 = s4[2 * E4 + e];
                    const float4 uv = u4[e];
                    float4 n0 = make_float4(ww0 * uv.x, ww0 * uv.y, ww0 * uv.z, ww0 * uv.w);
                    n0 = f4_fma(m00, o0, n0); n0 = f4_fma(m10, o1, n0); n0 = f4_fma(m20, o2, n0);
                    float4 n1 = make_float4(ww1 * uv.x, ww1 * uv.y, ww1 * uv.z, ww1 * uv.w);
                    n1 = f4_fma(m01, o0, n1); n1 = f4_fma(m11, o1, n1); n1 = f4_fma(m21, o2, n1);
                    float4 n2 = make_float4(ww2 * uv.x, ww2 * uv.y, ww2 * uv.z, ww2 * uv.w);
                    n2 = f4_fma(m02, o0, n2); n2 = f4_fma(m12, o1, n2); n2 = f4_fma(m22, o2, n2);
                    s4[e] = n0; s4[E4 + e] = n1; s4[2 * E4 + e] = n2;
                    float4 a = make_float4(wr0 * n0.x, wr0 * n0.y, wr0 * n0.z, wr0 * n0.w);
                    a = f4_fma(wr1, n1, a); a = f4_fma(wr2, n2, a);
                    reg[it] = a;
                    ss += f4_ss(a);
                }
            }
        }
        const float k = rsqrtf(block_sum(ss) / (float) E + eps);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = threadIdx.x + (it << 8);
            if (e < E4) {
                xo4[e] = f4_norm_mul(reg[it], k, n4[e]);
            }
        }
        return;
    }
    float ss = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float old[4];
        for (int k = 0; k < hc; ++k) old[k] = s[k * E + e];
        const float uv = ut[e];
        float a = 0.0f;
        for (int j = 0; j < hc; ++j) {
            float ns = 0.0f;
            for (int k = 0; k < hc; ++k) ns += mix[k + hc * j] * old[k];
            ns += ww[j] * uv;
            s[j * E + e] = ns;
            a += wr[j] * ns;
        }
        xo[e] = a;
        ss += a * a;
    }
    const float k = rsqrtf(block_sum(ss) / (float) E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        xo[e] = xo[e] * k * norm[e];
    }
}

__global__ void __launch_bounds__(256) k_hc_write_read2(float * S, int hc, int E, const float * mix, const float * ww,
                                                        const float * u, const float * wr1, const float * norm1,
                                                        float * x1, const float * wr2, const float * norm2, float * x2,
                                                        float eps) {
    const int t = blockIdx.x;
    float * s = S + (size_t) t * hc * E;
    const float * ut = u + (size_t) t * E;
    float * xo1 = x1 + (size_t) t * E;
    float * xo2 = x2 + (size_t) t * E;
    if ((E & 3) == 0 && E <= 4096 && hc == 3) {
        const int E4 = E >> 2;
        float4 * s4 = (float4 *) s;
        const float4 * u4 = (const float4 *) ut;
        const float4 * n14 = (const float4 *) norm1;
        const float4 * n24 = (const float4 *) norm2;
        float4 * o14 = (float4 *) xo1;
        float4 * o24 = (float4 *) xo2;
        const float m00 = mix[0], m10 = mix[1], m20 = mix[2];
        const float m01 = mix[3], m11 = mix[4], m21 = mix[5];
        const float m02 = mix[6], m12 = mix[7], m22 = mix[8];
        const float ww0 = ww[0], ww1 = ww[1], ww2 = ww[2];
        const float a0 = wr1[0], a1 = wr1[1], a2 = wr1[2];
        const float b0 = wr2[0], b1 = wr2[1], b2 = wr2[2];
        float4 r1[4], r2[4];
        float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = threadIdx.x + (it << 8);
            if (e < E4) {
                const float4 o0 = s4[e], o1 = s4[E4 + e], o2 = s4[2 * E4 + e];
                const float4 uv = u4[e];
                float4 n0 = make_float4(ww0 * uv.x, ww0 * uv.y, ww0 * uv.z, ww0 * uv.w);
                n0 = f4_fma(m00, o0, n0); n0 = f4_fma(m10, o1, n0); n0 = f4_fma(m20, o2, n0);
                float4 n1 = make_float4(ww1 * uv.x, ww1 * uv.y, ww1 * uv.z, ww1 * uv.w);
                n1 = f4_fma(m01, o0, n1); n1 = f4_fma(m11, o1, n1); n1 = f4_fma(m21, o2, n1);
                float4 n2 = make_float4(ww2 * uv.x, ww2 * uv.y, ww2 * uv.z, ww2 * uv.w);
                n2 = f4_fma(m02, o0, n2); n2 = f4_fma(m12, o1, n2); n2 = f4_fma(m22, o2, n2);
                s4[e] = n0; s4[E4 + e] = n1; s4[2 * E4 + e] = n2;
                float4 v1 = make_float4(a0 * n0.x, a0 * n0.y, a0 * n0.z, a0 * n0.w);
                v1 = f4_fma(a1, n1, v1); v1 = f4_fma(a2, n2, v1);
                float4 v2 = make_float4(b0 * n0.x, b0 * n0.y, b0 * n0.z, b0 * n0.w);
                v2 = f4_fma(b1, n1, v2); v2 = f4_fma(b2, n2, v2);
                r1[it] = v1;
                r2[it] = v2;
                ss1 += f4_ss(v1);
                ss2 += f4_ss(v2);
            }
        }
        float tot1 = 0.0f, tot2 = 0.0f;
        block_sum2(ss1, ss2, tot1, tot2);
        const float k1 = rsqrtf(tot1 / (float) E + eps);
        const float k2 = rsqrtf(tot2 / (float) E + eps);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = threadIdx.x + (it << 8);
            if (e < E4) {
                o14[e] = f4_norm_mul(r1[it], k1, n14[e]);
                o24[e] = f4_norm_mul(r2[it], k2, n24[e]);
            }
        }
        return;
    }
    float ss1 = 0.0f, ss2 = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float old[4];
        for (int k = 0; k < hc; ++k) old[k] = s[k * E + e];
        const float uv = ut[e];
        float a1 = 0.0f, a2 = 0.0f;
        for (int j = 0; j < hc; ++j) {
            float ns = 0.0f;
            for (int k = 0; k < hc; ++k) ns += mix[k + hc * j] * old[k];
            ns += ww[j] * uv;
            s[j * E + e] = ns;
            a1 += wr1[j] * ns;
            a2 += wr2[j] * ns;
        }
        xo1[e] = a1;
        xo2[e] = a2;
        ss1 += a1 * a1;
        ss2 += a2 * a2;
    }
    float tot1 = 0.0f, tot2 = 0.0f;
    block_sum2(ss1, ss2, tot1, tot2);
    const float k1 = rsqrtf(tot1 / (float) E + eps);
    const float k2 = rsqrtf(tot2 / (float) E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        xo1[e] = xo1[e] * k1 * norm1[e];
        xo2[e] = xo2[e] * k2 * norm2[e];
    }
}

__global__ void k_hc_write(float * S, int T, int hc, int E, const float * mix, const float * w, const float * u) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * E) {
        return;
    }
    const int t = (int) (i / E), e = (int) (i % E);
    float * s = S + (size_t) t * hc * E;
    float old[4];
    for (int k = 0; k < hc; ++k) {
        old[k] = s[k * E + e];
    }
    const float uv = u[i];
    for (int j = 0; j < hc; ++j) {
        float a = 0.0f;
        for (int k = 0; k < hc; ++k) {
            a += mix[k + hc * j] * old[k];
        }
        s[j * E + e] = a + w[j] * uv;
    }
}

__global__ void k_hc_fill(float * S, int T, int hc, int E, const float * e) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * E) {
        return;
    }
    const int t = (int) (i / E), c = (int) (i % E);
    for (int k = 0; k < hc; ++k) {
        S[((size_t) t * hc + k) * E + c] = e[i];
    }
}

// ---- recurrent layers

// Parallel causal conv1d + silu over both C and T for prefill (T >= 64): exact FP32 match with k_conv_silu.
__global__ void __launch_bounds__(256) k_conv_silu_par(const float * __restrict__ x, int T, int C, int K,
                                                       const float * __restrict__ state, const float * __restrict__ w,
                                                       float * __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * 32;
    if (c >= C || t0 >= T) {
        return;
    }
    const int t1 = min(T, t0 + 32);
    float wc[8];
    for (int k = 0; k < K; ++k) {
        wc[k] = w[(size_t) c * K + k];
    }
    float win[8];
    for (int k = 0; k < K - 1; ++k) {
        const int pos = t0 - (K - 1) + k;
        win[k] = pos < 0 ? state[(size_t) (pos + (K - 1)) * C + c] : x[(size_t) pos * C + c];
    }
    for (int t = t0; t < t1; ++t) {
        const float xv = x[(size_t) t * C + c];
        float a = 0.0f;
        for (int k = 0; k < K - 1; ++k) {
            a += win[k] * wc[k];
        }
        a += xv * wc[K - 1];
        out[(size_t) t * C + c] = d_silu(a);
        for (int k = 0; k + 1 < K - 1; ++k) {
            win[k] = win[k + 1];
        }
        if (K > 1) {
            win[K - 2] = xv;
        }
    }
}

__global__ void __launch_bounds__(256) k_conv_state_upd(const float * __restrict__ x, int T, int C, int K,
                                                        float * __restrict__ state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    for (int k = 0; k < K - 1; ++k) {
        state[(size_t) k * C + c] = x[(size_t) (T - (K - 1) + k) * C + c];
    }
}

__global__ void k_conv_silu(const float * x, int T, int C, int K, float * state, const float * w, float * out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    float win[8];  // K <= 8: the last K - 1 inputs
    for (int k = 0; k < K - 1; ++k) {
        win[k] = state[(size_t) k * C + c];
    }
    float wc[8];
    for (int k = 0; k < K; ++k) {
        wc[k] = w[(size_t) c * K + k];
    }
    for (int t = 0; t < T; ++t) {
        const float xv = x[(size_t) t * C + c];
        float a = 0.0f;
        for (int k = 0; k < K - 1; ++k) {
            a += win[k] * wc[k];
        }
        a += xv * wc[K - 1];
        out[(size_t) t * C + c] = d_silu(a);
        for (int k = 0; k + 1 < K - 1; ++k) {
            win[k] = win[k + 1];
        }
        if (K > 1) {
            win[K - 2] = xv;
        }
    }
    for (int k = 0; k < K - 1; ++k) {
        state[(size_t) k * C + c] = win[k];
    }
}

// One work-group per head, D (= the key / padded value width, 128) threads: thread j keeps column j of the state
// (S[i][j] for every key index i) in registers across the T inputs.
template <int D>
__global__ void k_gdp_scan(const float * mixed, int T, int C, int h, int v, int r, const float * beta_raw,
                           const float * alpha_raw, const float * dt_b, const float * ssm_a, float decay_min,
                           float * S, float * out) {
    const int hd = blockIdx.x, j = threadIdx.x;
    __shared__ float vec[D];
    float s[D];
    float * Sh = S + (size_t) hd * D * D;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        s[i] = Sh[(size_t) i * D + j];
    }
    const int nq = h * D, nk = h * D * r;
    const float scale = rsqrtf((float) D);
    for (int t = 0; t < T; ++t) {
        const float * mt = mixed + (size_t) t * C;
        float g = d_softplus(alpha_raw[(size_t) t * h + hd] + dt_b[hd]) * ssm_a[hd];
        if (decay_min < 0.0f) {
            g = fminf(0.0f, fmaxf(decay_min, g));
        }
        for (int st = 0; st < r; ++st) {
            const float kv = mt[nq + (st * h + hd) * D + j];
            const float kn = rsqrtf(block_sum(kv * kv) + 1e-6f);
            vec[j] = kv * kn;
            __syncthreads();
            const float vv = j < v ? mt[nq + nk + (st * h + hd) * v + j] : 0.0f;
            const float bt = d_sigmoid(beta_raw[(size_t) t * h * r + st * h + hd]);
            if (st == 0) {
                const float e = expf(g);
#pragma unroll
                for (int i = 0; i < D; ++i) {
                    s[i] *= e;
                }
            }
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < D; ++i) {
                a += s[i] * vec[i];
            }
            const float delta = (vv - a) * bt;
#pragma unroll
            for (int i = 0; i < D; ++i) {
                s[i] += vec[i] * delta;
            }
            __syncthreads();
        }
        const float qv = mt[hd * D + j];
        const float qn = rsqrtf(block_sum(qv * qv) + 1e-6f);
        vec[j] = qv * qn;
        __syncthreads();
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            a += s[i] * vec[i];
        }
        if (j < v) {
            out[((size_t) t * h + hd) * v + j] = a * scale;
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < D; ++i) {
        Sh[(size_t) i * D + j] = s[i];
    }
}

// The recurrence again, column-parallel: a column j of a head's state (S[:, j]) depends on the keys, its own value
// and the decay only, and only the columns j < v reach the output (the rest are the value's padding), so a
// work-group of one wave takes 32 of those columns of one head and computes the normalised q and k itself.
template <int D>
__global__ void __launch_bounds__(64) k_gdp_scan2(const float * mixed, int T, int C, int h, int v, int r,
                                                  const float * beta_raw, const float * alpha_raw, const float * dt_b,
                                                  const float * ssm_a, float decay_min, float * S, float * out) {
    const int hd = blockIdx.x, lane = threadIdx.x, j = blockIdx.y * blockDim.x + lane;
    __shared__ float vec[D];
    float s[D];
    float * Sh = S + (size_t) hd * D * D;
    const bool live = j < v;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        s[i] = live ? Sh[(size_t) i * D + j] : 0.0f;
    }
    const int nq = h * D, nk = h * D * r;
    const float scale = rsqrtf((float) D);
    constexpr int PER = D / 32;  // key values a lane normalises
    for (int t = 0; t < T; ++t) {
        const float * mt = mixed + (size_t) t * C;
        float g = d_softplus(alpha_raw[(size_t) t * h + hd] + dt_b[hd]) * ssm_a[hd];
        if (decay_min < 0.0f) {
            g = fminf(0.0f, fmaxf(decay_min, g));
        }
        for (int st = 0; st < r; ++st) {
            const float * kp = mt + nq + (st * h + hd) * D;
            float kv[PER], ss = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                kv[p] = kp[lane + 32 * p];
                ss += kv[p] * kv[p];
            }
            for (int o = 16; o > 0; o >>= 1) {
                ss += __shfl_xor(ss, o, 32);
            }
            const float kn = rsqrtf(ss + 1e-6f);
            __syncthreads();
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                vec[lane + 32 * p] = kv[p] * kn;
            }
            __syncthreads();
            const float vv = live ? mt[nq + nk + (st * h + hd) * v + j] : 0.0f;
            const float bt = d_sigmoid(beta_raw[(size_t) t * h * r + st * h + hd]);
            if (st == 0) {
                const float e = expf(g);
#pragma unroll
                for (int i = 0; i < D; ++i) {
                    s[i] *= e;
                }
            }
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < D; ++i) {
                a += s[i] * vec[i];
            }
            const float delta = (vv - a) * bt;
#pragma unroll
            for (int i = 0; i < D; ++i) {
                s[i] += vec[i] * delta;
            }
        }
        const float * qp = mt + hd * D;
        float qv[PER], ss = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            qv[p] = qp[lane + 32 * p];
            ss += qv[p] * qv[p];
        }
        for (int o = 16; o > 0; o >>= 1) {
            ss += __shfl_xor(ss, o, 32);
        }
        const float qn = rsqrtf(ss + 1e-6f);
        __syncthreads();
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            vec[lane + 32 * p] = qv[p] * qn;
        }
        __syncthreads();
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            a += s[i] * vec[i];
        }
        if (live) {
            out[((size_t) t * h + hd) * v + j] = a * scale;
        }
    }
    if (live) {
#pragma unroll
        for (int i = 0; i < D; ++i) {
            Sh[(size_t) i * D + j] = s[i];
        }
    }
}

__global__ void k_gate_norm(float * o, const float * gate, int h, int v, const float * norm, float eps) {
    const int row = blockIdx.x;  // t * h + head
    const int hd = row % h;
    float * p = o + (size_t) row * v;
    const float * g = gate + (size_t) row * v;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < v; c += blockDim.x) {
        const float a = p[c] * d_silu(g[c]);
        p[c] = a;
        ss += a * a;
    }
    const float k = rsqrtf(block_sum(ss) / (float) v + eps);
    for (int c = threadIdx.x; c < v; c += blockDim.x) {
        p[c] = p[c] * k * norm[hd * v + c];
    }
}

__global__ void k_layer_norm(const float * x, int ldx, float * y, int n, const float * w, const float * b, float eps) {
    const int t = blockIdx.x;
    const float * xr = x + (size_t) t * ldx;
    float * yr = y + (size_t) t * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        s += xr[i];
    }
    const float m = block_sum(s) / (float) n;
    float q = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = xr[i] - m;
        q += d * d;
    }
    const float k = rsqrtf(block_sum(q) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = (xr[i] - m) * k * w[i] + b[i];
    }
}

__global__ void k_relu2(float * u, int64_t n, float c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float t = c > 0.0f ? c * tanhf(u[i] / c) : u[i];
        const float r = fmaxf(t, 0.0f);
        u[i] = r * r;
    }
}

__global__ void k_add(float * y, const float * a, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] += a[i];
    }
}

// ---- attention

// one work-group per (block of 128 keys, input t): the G query rows of t in group memory, a thread a key
__global__ void k_attn_qk(const float * q, int G, int Dm, const int8_t * K, const float * ks, int n0, float * sc,
                          int ldsc, const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
    extern __shared__ float qs[];
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < G * Dm; i += blockDim.x) {
        qs[i] = q[(size_t) t * G * Dm + i];
    }
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n0 + t + 1) {
        return;
    }
    const char4 * kr = (const char4 *) (K + (size_t) j * Dm);
    float acc[16];
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.0f;
    }
    for (int i = 0; i < Dm / 4; ++i) {
        const char4 kq = kr[i];
        const float k0 = (float) kq.x, k1 = (float) kq.y, k2 = (float) kq.z, k3 = (float) kq.w;
        for (int g = 0; g < G; ++g) {
            const float * qq = qs + g * Dm + 4 * i;
            acc[g] += qq[0] * k0 + qq[1] * k1 + qq[2] * k2 + qq[3] * k3;
        }
    }
    const float sj = ks[j];
    for (int g = 0; g < G; ++g) {
        sc[((size_t) t * G + g) * ldsc + j] = acc[g] * sj;
    }
}

__global__ void k_attn_softmax(float * sc, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk,
                               const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
    const int t = blockIdx.x / H;
    float * row = sc + (size_t) blockIdx.x * ldsc;
    const int nt = n0 + t + 1;
    const uint8_t * kp = keep ? keep + (size_t) t * ldk : nullptr;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        if (!kp || kp[j]) {
            mx = fmaxf(mx, row[j] * scale);
        }
    }
    __shared__ float part[32];
    __shared__ float bm;
    {
        float v = mx;
        for (int o = warpSize / 2; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_xor(v, o));
        }
        if (threadIdx.x % warpSize == 0) {
            part[threadIdx.x / warpSize] = v;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = -INFINITY;
            for (int i = 0; i < (int) (blockDim.x / warpSize); ++i) {
                m = fmaxf(m, part[i]);
            }
            bm = m;
        }
        __syncthreads();
    }
    const float m = bm;
    float s = 0.0f;
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        const float e = (!kp || kp[j]) ? expf(row[j] * scale - m) : 0.0f;
        row[j] = e;
        s += e;
    }
    const float inv = 1.0f / block_sum(s);
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        row[j] *= inv;
    }
}

// one work-group per (input t, key split): a thread per value index d (blockDim == D), every head in registers, V
// read once a split; the splits' sums go to part[t][split][H][D] (out itself when there is one split)
__global__ void k_attn_pv(const float * p, int H, int ldsc, int n0, const int8_t * V, const float * vs, int D,
                          int kspl, float * out, const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
    const int t = blockIdx.x, d = threadIdx.x, sp = blockIdx.y, nsp = gridDim.y;
    const int nt = n0 + t + 1;
    const int j0 = sp * kspl, j1 = min(nt, j0 + kspl);
    float acc[16];
    for (int h = 0; h < H; ++h) {
        acc[h] = 0.0f;
    }
    const float * pr = p + (size_t) t * H * ldsc;
    for (int j = j0; j < j1; ++j) {
        const float vv = (float) V[(size_t) j * D + d] * vs[j];
        for (int h = 0; h < H; ++h) {
            acc[h] += pr[(size_t) h * ldsc + j] * vv;
        }
    }
    float * o = out + ((size_t) t * nsp + sp) * H * D;
    for (int h = 0; h < H; ++h) {
        o[(size_t) h * D + d] = acc[h];
    }
}

// out[t][i] = sum over the splits of part[t][split][i]
// The decode steps' attention over the indexer's kept keys only: idx[t][0 .. cnt[t]) lists them (topk_mask's list),
// the scores sit in their list order (sc[t][g][jj] for key idx[t][jj]). The same per-key arithmetic as k_attn_qk /
// k_attn_softmax / k_attn_pv over the whole context with the mask; only the sums' order differs.
__global__ void k_attn_qk_idx(const float * q, int G, int Dm, const int8_t * K, const float * ks, const int32_t * idx,
                              const int32_t * cnt, int ldi, float * sc, int ldsc) {
    const int t = blockIdx.y;
    const int n = cnt[t];
    if ((int) (blockIdx.x * blockDim.x) >= n) {
        return;
    }
    extern __shared__ float qs[];
    for (int i = threadIdx.x; i < G * Dm; i += blockDim.x) {
        qs[i] = q[(size_t) t * G * Dm + i];
    }
    __syncthreads();
    const int jj = blockIdx.x * blockDim.x + threadIdx.x;
    if (jj >= n) {
        return;
    }
    const int j = idx[(size_t) t * ldi + jj];
    const char4 * kr = (const char4 *) (K + (size_t) j * Dm);
    float acc[16];
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.0f;
    }
    for (int i = 0; i < Dm / 4; ++i) {
        const char4 kq = kr[i];
        const float k0 = (float) kq.x, k1 = (float) kq.y, k2 = (float) kq.z, k3 = (float) kq.w;
        for (int g = 0; g < G; ++g) {
            const float * qq = qs + g * Dm + 4 * i;
            acc[g] += qq[0] * k0 + qq[1] * k1 + qq[2] * k2 + qq[3] * k3;
        }
    }
    const float sj = ks[j];
    for (int g = 0; g < G; ++g) {
        sc[((size_t) t * G + g) * ldsc + jj] = acc[g] * sj;
    }
}

// the same with the heads split over 4 threads a key (G == 16: 4 heads a thread), 64 keys a work-group of 256
__global__ void __launch_bounds__(256) k_attn_qk_idx4(const float * q, int Dm, const int8_t * K, const float * ks,
                                                      const int32_t * idx, const int32_t * cnt, int ldi, float * sc,
                                                      int ldsc) {
    const int t = blockIdx.y;
    const int n = cnt[t];
    if ((int) (blockIdx.x * 64) >= n) {
        return;
    }
    extern __shared__ float qs[];
    for (int i = threadIdx.x; i < 16 * Dm; i += blockDim.x) {
        qs[i] = q[(size_t) t * 16 * Dm + i];
    }
    __syncthreads();
    const int jj = blockIdx.x * 64 + (threadIdx.x & 63);
    const int g0 = (threadIdx.x >> 6) * 4;
    if (jj >= n) {
        return;
    }
    const int j = idx[(size_t) t * ldi + jj];
    const char4 * kr = (const char4 *) (K + (size_t) j * Dm);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < Dm / 4; ++i) {
        const char4 kq = kr[i];
        const float k0 = (float) kq.x, k1 = (float) kq.y, k2 = (float) kq.z, k3 = (float) kq.w;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float * qq = qs + (g0 + g) * Dm + 4 * i;
            acc[g] += qq[0] * k0 + qq[1] * k1 + qq[2] * k2 + qq[3] * k3;
        }
    }
    const float sj = ks[j];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        sc[((size_t) t * 16 + g0 + g) * ldsc + jj] = acc[g] * sj;
    }
}

__global__ void k_attn_softmax_cnt(float * sc, int H, int ldsc, const int32_t * cnt, float scale) {
    const int t = blockIdx.x / H;
    float * row = sc + (size_t) blockIdx.x * ldsc;
    const int nt = cnt[t];
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        mx = fmaxf(mx, row[j] * scale);
    }
    __shared__ float part[32];
    __shared__ float bm;
    {
        float v = mx;
        for (int o = warpSize / 2; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_xor(v, o));
        }
        if (threadIdx.x % warpSize == 0) {
            part[threadIdx.x / warpSize] = v;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = -INFINITY;
            for (int i = 0; i < (int) (blockDim.x / warpSize); ++i) {
                m = fmaxf(m, part[i]);
            }
            bm = m;
        }
        __syncthreads();
    }
    const float m = bm;
    float s = 0.0f;
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        const float e = expf(row[j] * scale - m);
        row[j] = e;
        s += e;
    }
    const float inv = 1.0f / block_sum(s);
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        row[j] *= inv;
    }
}

__global__ void k_attn_pv_idx(const float * p, int H, int ldsc, const int32_t * idx, const int32_t * cnt, int ldi,
                              const int8_t * V, const float * vs, int D, int kspl, float * out) {
    const int t = blockIdx.x, d = threadIdx.x, sp = blockIdx.y, nsp = gridDim.y;
    const int n = cnt[t];
    const int j0 = sp * kspl, j1 = min(n, j0 + kspl);
    float acc[16];
    for (int h = 0; h < H; ++h) {
        acc[h] = 0.0f;
    }
    const float * pr = p + (size_t) t * H * ldsc;
    const int32_t * ir = idx + (size_t) t * ldi;
    for (int jj = j0; jj < j1; ++jj) {
        const int j = ir[jj];
        const float vv = (float) V[(size_t) j * D + d] * vs[j];
        for (int h = 0; h < H; ++h) {
            acc[h] += pr[(size_t) h * ldsc + jj] * vv;
        }
    }
    float * o = out + ((size_t) t * nsp + sp) * H * D;
    for (int h = 0; h < H; ++h) {
        o[(size_t) h * D + d] = acc[h];
    }
}

// The decode steps' indexer score (IH == 4, ID == 128): a thread per key, its row in 16-byte loads, the query and the
// head weights in LDS. The same FMA order as k_idx_score (bit-identical), without its byte loads' latency chain.
__global__ void __launch_bounds__(256) k_idx_score_dec(const float * __restrict__ q, const float * __restrict__ w,
                                                       const int8_t * __restrict__ ik, const float * __restrict__ iks,
                                                       int n0, float scale, float * __restrict__ sc, int ldsc,
                                                       const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
    const int t = blockIdx.y, nt = n0 + t + 1;
    if ((int) (blockIdx.x * blockDim.x) >= nt) {
        return;
    }
    __shared__ float4 qs[128];  // [head][32 float4]
    __shared__ float ws[4];
    if (threadIdx.x < 128) {
        qs[threadIdx.x] = ((const float4 *) (q + (size_t) t * 512))[threadIdx.x];
    }
    if (threadIdx.x < 4) {
        ws[threadIdx.x] = w[t * 4 + threadIdx.x];
    }
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nt) {
        return;
    }
    const int4 * kr = (const int4 *) (ik + (size_t) j * 128);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int4 v = kr[c];
        const int vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float k0 = (float) (int8_t) vv[u], k1 = (float) (int8_t) (vv[u] >> 8),
                        k2 = (float) (int8_t) (vv[u] >> 16), k3 = (float) (vv[u] >> 24);
            const int m = 4 * c + u;
            const float4 q0 = qs[m], q1 = qs[32 + m], q2 = qs[64 + m], q3 = qs[96 + m];
            a0 = fmaf(q0.x, k0, a0); a0 = fmaf(q0.y, k1, a0); a0 = fmaf(q0.z, k2, a0); a0 = fmaf(q0.w, k3, a0);
            a1 = fmaf(q1.x, k0, a1); a1 = fmaf(q1.y, k1, a1); a1 = fmaf(q1.z, k2, a1); a1 = fmaf(q1.w, k3, a1);
            a2 = fmaf(q2.x, k0, a2); a2 = fmaf(q2.y, k1, a2); a2 = fmaf(q2.z, k2, a2); a2 = fmaf(q2.w, k3, a2);
            a3 = fmaf(q3.x, k0, a3); a3 = fmaf(q3.y, k1, a3); a3 = fmaf(q3.z, k2, a3); a3 = fmaf(q3.w, k3, a3);
        }
    }
    const float sj = iks[j];
    float s = 0.0f;
    s = fmaf(fmaxf(a0 * sj, 0.0f), ws[0], s);
    s = fmaf(fmaxf(a1 * sj, 0.0f), ws[1], s);
    s = fmaf(fmaxf(a2 * sj, 0.0f), ws[2], s);
    s = fmaf(fmaxf(a3 * sj, 0.0f), ws[3], s);
    sc[(size_t) t * ldsc + j] = s * scale;
}

__global__ void k_split_sum(const float * part, int nsp, int n, float * out) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = 0.0f;
        for (int s2 = 0; s2 < nsp; ++s2) {
            a += part[((size_t) t * nsp + s2) * n + i];
        }
        out[(size_t) t * n + i] = a;
    }
}

// Exact FP32 tiled indexer score for prefill (IH == 4, ID == 128): 64x64 (token x key) tile, 4x4 register micro-tile.
// Skips the upper causal triangle completely and reuses int8 keys across 64 tokens per block.
__global__ void __launch_bounds__(256) k_idx_score_tiled(const float * __restrict__ q, const float * __restrict__ w,
                                                         int T, const int8_t * __restrict__ ik,
                                                         const float * __restrict__ iks, int n0, float scale,
                                                         float * __restrict__ sc, int ldsc) {
    constexpr int BT = 64, BK = 64, IH = 4, ID = 128;
    const int j0 = blockIdx.x * BK;
    const int t0 = blockIdx.y * BT;
    const int t_lim = min(T, t0 + BT);
    if (j0 > n0 + t_lim - 1) {
        return;
    }
    __shared__ float smQ[BT][33];
    __shared__ float smK[BK][33];
    __shared__ float smS[BK];
    __shared__ float smW[BT][IH];

    const int tid = threadIdx.x;
    const int tr = tid >> 4, tc = tid & 15;  // 16 x 16 grid -> 4x4 micro-tile
    if (tid < BK) {
        const int j = j0 + tid;
        smS[tid] = (j <= n0 + t_lim - 1) ? iks[j] : 0.0f;
    }
    if (tid < BT * IH) {
        const int tt = tid >> 2, hh = tid & 3;
        smW[tt][hh] = (t0 + tt < T) ? w[(size_t) (t0 + tt) * IH + hh] : 0.0f;
    }

    float tot[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) tot[i][j] = 0.0f;

    const int lr = tid >> 2, lk = tid & 3;  // 64 rows x 4 chunks of 8 values = 32 cols
    for (int h = 0; h < IH; ++h) {
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        for (int kk = 0; kk < ID; kk += 32) {
            const int gt = t0 + lr;
            if (gt < T) {
                const float4 * qp = (const float4 *) (q + ((size_t) gt * IH + h) * ID + kk + lk * 8);
                const float4 q0 = qp[0], q1 = qp[1];
                smQ[lr][lk * 8 + 0] = q0.x; smQ[lr][lk * 8 + 1] = q0.y;
                smQ[lr][lk * 8 + 2] = q0.z; smQ[lr][lk * 8 + 3] = q0.w;
                smQ[lr][lk * 8 + 4] = q1.x; smQ[lr][lk * 8 + 5] = q1.y;
                smQ[lr][lk * 8 + 6] = q1.z; smQ[lr][lk * 8 + 7] = q1.w;
            } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) smQ[lr][lk * 8 + u] = 0.0f;
            }
            const int gj = j0 + lr;
            if (gj <= n0 + t_lim - 1) {
                const int2 kv = *(const int2 *) (ik + (size_t) gj * ID + kk + lk * 8);
                const int8_t * kb = (const int8_t *) &kv;
#pragma unroll
                for (int u = 0; u < 8; ++u) smK[lr][lk * 8 + u] = (float) kb[u];
            } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) smK[lr][lk * 8 + u] = 0.0f;
            }
            __syncthreads();

#pragma unroll 4
            for (int d = 0; d < 32; ++d) {
                const float q0 = smQ[tr * 4 + 0][d], q1 = smQ[tr * 4 + 1][d];
                const float q2 = smQ[tr * 4 + 2][d], q3 = smQ[tr * 4 + 3][d];
                const float k0 = smK[tc * 4 + 0][d], k1 = smK[tc * 4 + 1][d];
                const float k2 = smK[tc * 4 + 2][d], k3 = smK[tc * 4 + 3][d];
                acc[0][0] = fmaf(q0, k0, acc[0][0]); acc[0][1] = fmaf(q0, k1, acc[0][1]);
                acc[0][2] = fmaf(q0, k2, acc[0][2]); acc[0][3] = fmaf(q0, k3, acc[0][3]);
                acc[1][0] = fmaf(q1, k0, acc[1][0]); acc[1][1] = fmaf(q1, k1, acc[1][1]);
                acc[1][2] = fmaf(q1, k2, acc[1][2]); acc[1][3] = fmaf(q1, k3, acc[1][3]);
                acc[2][0] = fmaf(q2, k0, acc[2][0]); acc[2][1] = fmaf(q2, k1, acc[2][1]);
                acc[2][2] = fmaf(q2, k2, acc[2][2]); acc[2][3] = fmaf(q2, k3, acc[2][3]);
                acc[3][0] = fmaf(q3, k0, acc[3][0]); acc[3][1] = fmaf(q3, k1, acc[3][1]);
                acc[3][2] = fmaf(q3, k2, acc[3][2]); acc[3][3] = fmaf(q3, k3, acc[3][3]);
            }
            __syncthreads();
        }
        const float sj0 = smS[tc * 4 + 0], sj1 = smS[tc * 4 + 1];
        const float sj2 = smS[tc * 4 + 2], sj3 = smS[tc * 4 + 3];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float wt = smW[tr * 4 + i][h];
            tot[i][0] = fmaf(fmaxf(acc[i][0] * sj0, 0.0f), wt, tot[i][0]);
            tot[i][1] = fmaf(fmaxf(acc[i][1] * sj1, 0.0f), wt, tot[i][1]);
            tot[i][2] = fmaf(fmaxf(acc[i][2] * sj2, 0.0f), wt, tot[i][2]);
            tot[i][3] = fmaf(fmaxf(acc[i][3] * sj3, 0.0f), wt, tot[i][3]);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = t0 + tr * 4 + i;
        if (gt < T) {
            float * dst = sc + (size_t) gt * ldsc + j0 + tc * 4;
            const int lim = n0 + gt;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j0 + tc * 4 + j <= lim) {
                    dst[j] = tot[i][j] * scale;
                }
            }
        }
    }
}

__global__ void k_idx_score(const float * q, const float * w, int IH, int ID, const int8_t * ik, const float * iks,
                            int n0, float scale, float * sc, int ldsc, const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
    extern __shared__ float qs[];
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < IH * ID; i += blockDim.x) {
        qs[i] = q[(size_t) t * IH * ID + i];
    }
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n0 + t + 1) {
        return;
    }
    const int8_t * kr = ik + (size_t) j * ID;
    const float sj = iks[j];
    float s = 0.0f;
    for (int h = 0; h < IH; ++h) {
        float a = 0.0f;
        for (int i = 0; i < ID; ++i) {
            a += qs[h * ID + i] * (float) kr[i];
        }
        s += fmaxf(a * sj, 0.0f) * w[t * IH + h];
    }
    sc[(size_t) t * ldsc + j] = s * scale;
}

__global__ void k_quant_rows(const float * x, int n, int8_t * q, float * s, int n0, const int32_t * dpos) {
    const int t = blockIdx.x;
    const int row = (dpos ? *dpos : n0) + t;
    q += (size_t) row * n - (size_t) t * n;  // row t of the call lands at cache row n0 + t
    s += row - t;
    const float * xr = x + (size_t) t * n;
    float m = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        m = fmaxf(m, fabsf(xr[i]));
    }
    __shared__ float part[32];
    __shared__ float bm;
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor(m, o));
    }
    if (threadIdx.x % warpSize == 0) {
        part[threadIdx.x / warpSize] = m;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = 0.0f;
        for (int i = 0; i < (int) (blockDim.x / warpSize); ++i) {
            v = fmaxf(v, part[i]);
        }
        bm = v;
        s[t] = v / 127.0f;
    }
    __syncthreads();
    const float inv = bm > 0.0f ? 127.0f / bm : 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        q[(size_t) t * n + i] = (int8_t) __float2int_rn(xr[i] * inv);
    }
}

// The indexer's top-k as a mask: for input t (keys j < nt = n0 + t + 1), keep[t][j] = 1 for the K best scores
// (every key when nt <= K; ties at the K-th score go to the lower keys), 0 elsewhere up to ld. One work-group of
// 1024 threads a row: a radix select over the scores' ordered bits (4 passes of 8 bits), then a pass that writes the
// mask with a prefix count of the ties.
__device__ __forceinline__ uint32_t f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(1024) k_topk_mask(const float * sc, int ldsc, int n0, int K, uint8_t * keep, int ldk,
                                                    const int32_t * dpos, int32_t * idx, int32_t * cnt, int ldi) {
    if (dpos) {
        n0 = *dpos;
    }
    const int t = blockIdx.x, nt = n0 + t + 1;
    const float * row = sc + (size_t) t * ldsc;
    uint8_t * kp = keep ? keep + (size_t) t * ldk : nullptr;
    int32_t * ir = idx ? idx + (size_t) t * ldi : nullptr;
    if (nt <= K) {
        if (kp) {
            for (int j = threadIdx.x; j < ldk; j += blockDim.x) {
                kp[j] = j < nt ? 1 : 0;
            }
        }
        if (ir) {
            for (int j = threadIdx.x; j < nt; j += blockDim.x) {
                ir[j] = j;
            }
            if (threadIdx.x == 0) {
                cnt[t] = nt;
            }
        }
        return;
    }
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix, mask_hi, want;
    __shared__ uint32_t wsums[32];
    if (threadIdx.x == 0) {
        prefix = 0;
        mask_hi = 0;
        want = (uint32_t) K;  // the rank (from the top) still to find inside the current prefix
    }
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            hist[i] = 0;
        }
        __syncthreads();
        const uint32_t pf = prefix, mh = mask_hi;
        for (int j = threadIdx.x; j < nt; j += blockDim.x) {
            const uint32_t k = f2key(row[j]);
            if ((k & mh) == pf) {
                atomicAdd(&hist[(k >> shift) & 255], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0, w = want;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + hist[b] >= w) {
                    break;
                }
                acc += hist[b];
            }
            want = w - acc;
            prefix = pf | ((uint32_t) b << shift);
            mask_hi = mh | (255u << shift);
        }
        __syncthreads();
    }
    // prefix is the K-th best key; `want` of the keys equal to it are kept, the lowest first
    const uint32_t thr = prefix, need = want;
    uint32_t base = 0, kbase = 0;
    __shared__ uint32_t ksums[32];
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize, nw = blockDim.x / warpSize;
    const int jend = kp ? ldk : nt;  // (the list alone: the causal keys only)
    for (int j0 = 0; j0 < jend; j0 += blockDim.x) {
        const int j = j0 + threadIdx.x;
        uint32_t k = 0;
        bool eq = false, gt = false;
        if (j < nt) {
            k = f2key(row[j]);
            gt = k > thr;
            eq = k == thr;
        }
        // the ties' exclusive prefix count inside this chunk
        uint32_t c = eq ? 1u : 0u;
        uint32_t incl = c;
        for (int o = 1; o < warpSize; o <<= 1) {
            const uint32_t v = __shfl_up(incl, o);
            if (lane >= o) {
                incl += v;
            }
        }
        if (lane == warpSize - 1) {
            wsums[wv] = incl;
        }
        __syncthreads();
        uint32_t before = 0;
        for (int w2 = 0; w2 < wv; ++w2) {
            before += wsums[w2];
        }
        uint32_t chunk = 0;
        for (int w2 = 0; w2 < nw; ++w2) {
            chunk += wsums[w2];
        }
        const uint32_t rank = base + before + incl - c;
        const bool kept = gt || (eq && rank < need);
        if (kp && j < ldk) {
            kp[j] = kept ? 1 : 0;
        }
        base += chunk;
        if (ir) {
            // the kept keys' list in key order: the rank among the kept ones of this chunk
            const unsigned long long bm = __ballot(kept);
            const uint32_t pre = (uint32_t) __popcll(bm & ((1ull << lane) - 1ull));
            if (lane == 0) {
                ksums[wv] = (uint32_t) __popcll(bm);
            }
            __syncthreads();
            uint32_t kb = 0, kc = 0;
            for (int w2 = 0; w2 < nw; ++w2) {
                kb += w2 < wv ? ksums[w2] : 0u;
                kc += ksums[w2];
            }
            if (kept) {
                ir[kbase + kb + pre] = j;
            }
            kbase += kc;
        }
        __syncthreads();
    }
    if (ir && threadIdx.x == 0) {
        cnt[t] = (int32_t) kbase;
    }
}

// an exclusive prefix sum over the work-group's threads (ws: 33 words of LDS; total: the sum of all)
__device__ __forceinline__ uint32_t block_excl_scan(uint32_t v, uint32_t * ws, uint32_t & total) {
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize, nw = blockDim.x / warpSize;
    uint32_t inc = v;
    for (int o = 1; o < warpSize; o <<= 1) {
        const uint32_t u = __shfl_up(inc, o);
        if (lane >= o) {
            inc += u;
        }
    }
    if (lane == warpSize - 1) {
        ws[wv] = inc;
    }
    __syncthreads();
    if (wv == 0) {
        const uint32_t x = lane < nw ? ws[lane] : 0u;
        uint32_t xi = x;
        for (int o = 1; o < warpSize; o <<= 1) {
            const uint32_t u = __shfl_up(xi, o);
            if (lane >= o) {
                xi += u;
            }
        }
        if (lane < nw) {
            ws[lane] = xi - x;
        }
        if (lane == warpSize - 1) {
            ws[32] = xi;
        }
    }
    __syncthreads();
    const uint32_t r = ws[wv] + inc - v;
    total = ws[32];
    __syncthreads();
    return r;
}

// topk_mask's list alone (the decode steps'): the same keys (the K best, the lowest of the K-th's ties first) in key
// order. One histogram; in the first pass the lanes of a wave that share a bin add once (their ballot's count); the
// radix bin found by a wave; the list built from 8 consecutive keys a thread.
__global__ void __launch_bounds__(1024) k_topk_list(const float * __restrict__ sc, int ldsc, int n0, int K,
                                                  const int32_t * dpos, int32_t * __restrict__ idx,
                                                  int32_t * __restrict__ cnt, int ldi) {
    if (dpos) {
        n0 = *dpos;
    }
    const int t = blockIdx.x, nt = n0 + t + 1;
    const float * row = sc + (size_t) t * ldsc;
    int32_t * ir = idx + (size_t) t * ldi;
    if (nt <= K) {
        for (int j = threadIdx.x; j < nt; j += blockDim.x) {
            ir[j] = j;
        }
        if (threadIdx.x == 0) {
            cnt[t] = nt;
        }
        return;
    }
    __shared__ uint32_t hist[256];
    __shared__ uint32_t ws[33];
    __shared__ uint32_t prefix, mask_hi, want;
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    if (threadIdx.x == 0) {
        prefix = 0;
        mask_hi = 0;
        want = (uint32_t) K;
    }
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) {
            hist[threadIdx.x] = 0;
        }
        __syncthreads();
        const uint32_t pf = prefix, mh = mask_hi;
        const bool agg = pass == 0;  // (the first digit: few distinct bins, most lanes on one)
        for (int j0 = 0; j0 < nt; j0 += 8 * (int) blockDim.x) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int j = j0 + u * (int) blockDim.x + (int) threadIdx.x;
                v[u] = j < nt ? row[j] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int j = j0 + u * (int) blockDim.x + (int) threadIdx.x;
                const uint32_t k = f2key(v[u]);
                bool act = j < nt && (k & mh) == pf;
                const uint32_t bin = (k >> shift) & 255;
                if (agg) {
                    unsigned long long am = __ballot(act);
                    while (am) {
                        const int ld = __ffsll((long long) am) - 1;
                        const uint32_t lb = __shfl(bin, ld);
                        const unsigned long long m = __ballot(act && bin == lb);
                        if (lane == ld) {
                            atomicAdd(&hist[lb], (uint32_t) __popcll(m));
                        }
                        act = act && bin != lb;
                        am &= ~m;
                    }
                } else if (act) {
                    atomicAdd(&hist[bin], 1u);
                }
            }
        }
        __syncthreads();
        if (wv == 0) {
            uint32_t c[8], ls = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                c[u] = hist[255 - 8 * lane - u];
                ls += c[u];
            }
            uint32_t inc = ls;
            for (int o = 1; o < warpSize; o <<= 1) {
                const uint32_t u = __shfl_up(inc, o);
                if (lane >= o) {
                    inc += u;
                }
            }
            const uint32_t w = want;
            const unsigned long long bal = __ballot(inc >= w);
            const int L = __ffsll((long long) bal) - 1;
            if (lane == L) {
                uint32_t acc = inc - ls;
                int b = 255 - 8 * lane - 7;
                for (int u = 0; u < 8; ++u) {
                    if (acc + c[u] >= w) {
                        b = 255 - 8 * lane - u;
                        break;
                    }
                    acc += c[u];
                }
                want = w - acc;
                prefix = pf | ((uint32_t) b << shift);
                mask_hi = mh | (255u << shift);
            }
        }
        __syncthreads();
    }
    const uint32_t thr = prefix, need = want;
    uint32_t eq_base = 0, out_base = 0;
    for (int j0 = 0; j0 < nt; j0 += 8 * (int) blockDim.x) {
        const int jb = j0 + 8 * (int) threadIdx.x;
        uint32_t kk[8];
        uint32_t ce = 0, cg = 0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = jb + u;
            kk[u] = j < nt ? f2key(row[j]) : 0u;
            ce += (j < nt && kk[u] == thr) ? 1u : 0u;
            cg += (j < nt && kk[u] > thr) ? 1u : 0u;
        }
        uint32_t tot_e = 0, tot_k = 0;
        const uint32_t re = eq_base + block_excl_scan(ce, ws, tot_e);
        uint32_t ck = cg, r = re;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (jb + u < nt && kk[u] == thr) {
                ck += r < need ? 1u : 0u;
                ++r;
            }
        }
        uint32_t ro = out_base + block_excl_scan(ck, ws, tot_k);
        r = re;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = jb + u;
            if (j < nt) {
                const bool eq = kk[u] == thr;
                const bool kept = kk[u] > thr || (eq && r < need);
                r += eq ? 1u : 0u;
                if (kept) {
                    ir[ro++] = j;
                }
            }
        }
        eq_base += tot_e;
        out_base += tot_k;
    }
    if (threadIdx.x == 0) {
        cnt[t] = (int32_t) out_base;
    }
}

__global__ void k_gather_rows(const float * __restrict__ x, const int32_t * __restrict__ rows, int n,
                              float * __restrict__ g) {
    const int i = blockIdx.x;
    const float * src = x + (size_t) rows[i] * n;
    float * dst = g + (size_t) i * n;
    if ((n & 3) == 0) {
        const float4 * s4 = (const float4 *) src;
        float4 * d4 = (float4 *) dst;
        const int n4 = n >> 2;
        for (int c = threadIdx.x; c < n4; c += blockDim.x) {
            d4[c] = s4[c];
        }
        return;
    }
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        dst[c] = src[c];
    }
}

__global__ void k_combine_rows(const float * __restrict__ o, const int32_t * __restrict__ pos,
                               const float * __restrict__ w, int k_, int n, float * __restrict__ y) {
    const int t = blockIdx.x;
    if ((n & 3) == 0 && k_ <= 16) {
        int32_t p[16];
        float wt[16];
        for (int k = 0; k < k_; ++k) {
            p[k] = pos[t * k_ + k];
            wt[k] = w[t * k_ + k];
        }
        float4 * y4 = (float4 *) (y + (size_t) t * n);
        const int n4 = n >> 2;
        for (int c = threadIdx.x; c < n4; c += blockDim.x) {
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k = 0; k < k_; ++k) {
                const float4 v = ((const float4 *) (o + (size_t) p[k] * n))[c];
                const float wk = wt[k];
                a.x = fmaf(wk, v.x, a.x);
                a.y = fmaf(wk, v.y, a.y);
                a.z = fmaf(wk, v.z, a.z);
                a.w = fmaf(wk, v.w, a.w);
            }
            y4[c] = a;
        }
        return;
    }
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < k_; ++k) {
            a += w[t * k_ + k] * o[(size_t) pos[t * k_ + k] * n + c];
        }
        y[(size_t) t * n + c] = a;
    }
}

// ---- the routed experts at decode

__global__ void k_route_topk(const float * logits, int NE, int NU, const float * bias, int bias_on_logits, int norm,
                             float scale, int32_t * sel, float * wts) {
    const int t = blockIdx.x;
    __shared__ float sv[1024], pv[1024];
    __shared__ float rv[32];
    __shared__ int   ri[32];
    __shared__ int   pick[64];
    const float * lg = logits + (size_t) t * NE;
    for (int e = threadIdx.x; e < NE; e += blockDim.x) {
        const float p = d_sigmoid(lg[e]);
        pv[e] = p;
        sv[e] = (bias_on_logits ? lg[e] : p) + bias[e];
    }
    __syncthreads();
    for (int k = 0; k < NU; ++k) {
        float bv = -INFINITY;
        int   bi = 0x7fffffff;
        for (int e = threadIdx.x; e < NE; e += blockDim.x) {
            const float v = sv[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        for (int o = warpSize / 2; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o);
            const int   oi = __shfl_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (threadIdx.x % warpSize == 0) {
            rv[threadIdx.x / warpSize] = bv;
            ri[threadIdx.x / warpSize] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float v = rv[0];
            int   i = ri[0];
            for (int w = 1; w < (int) (blockDim.x / warpSize); ++w) {
                if (rv[w] > v || (rv[w] == v && ri[w] < i)) {
                    v = rv[w];
                    i = ri[w];
                }
            }
            if (i == 0x7fffffff) {
                i = k < NE ? k : 0;
            }
            pick[k] = i;
            sv[i]   = -INFINITY;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float wsum = 0.0f;  // in selection order, as the reference
        for (int k = 0; k < NU; ++k) {
            wsum += pv[pick[k]];
        }
        wsum = fmaxf(wsum, 6.103515625e-5f);
        // ascending expert order (the order the reference sums the experts in)
        for (int a = 1; a < NU; ++a) {
            const int v = pick[a];
            int       b = a - 1;
            while (b >= 0 && pick[b] > v) {
                pick[b + 1] = pick[b];
                --b;
            }
            pick[b + 1] = v;
        }
        for (int k = 0; k < NU; ++k) {
            const int e = pick[k];
            float     w = pv[e];
            if (norm) {
                w = w / wsum;
            }
            sel[t * NU + k] = e;
            wts[t * NU + k] = w * scale;
        }
    }
}

// Zero-barrier wave32 register-resident top-k router for NE <= 512 (exact tie-breaking & selection-order wsum).
__global__ void __launch_bounds__(32) k_route_topk_w32(const float * logits, int NE, int NU, const float * bias,
                                                       int bias_on_logits, int norm, float scale, int32_t * sel,
                                                       float * wts) {
    __shared__ int   pick[64];
    __shared__ float pp[64];
    const int t = blockIdx.x, lane = threadIdx.x;
    const float * lg = logits + (size_t) t * NE;
    float sv[16], pv[16];
    const int M = (NE + 31) >> 5;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + (i << 5);
        if (i < M && e < NE) {
            const float l = lg[e];
            const float p = d_sigmoid(l);
            pv[i] = p;
            sv[i] = (bias_on_logits ? l : p) + bias[e];
        } else {
            pv[i] = 0.0f;
            sv[i] = -INFINITY;
        }
    }
    float wsum = 0.0f;
    for (int k = 0; k < NU; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        int bm = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + (i << 5);
            const float v = sv[i];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
                bm = i;
            }
        }
        const float my_p = pv[bm];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi == 0x7fffffff) {
            bi = k < NE ? k : 0;
        }
        const float bp = __shfl(my_p, bi & 31, 32);
        if ((bi & 31) == lane) {
            const int idx = bi >> 5;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i == idx) sv[i] = -INFINITY;
            }
        }
        if (lane == 0) {
            pick[k] = bi;
            pp[k] = bp;
            wsum += bp;
        }
    }
    if (lane == 0) {
        wsum = fmaxf(wsum, 6.103515625e-5f);
        for (int a = 1; a < NU; ++a) {
            const int v = pick[a];
            const float pa = pp[a];
            int b = a - 1;
            while (b >= 0 && pick[b] > v) {
                pick[b + 1] = pick[b];
                pp[b + 1] = pp[b];
                --b;
            }
            pick[b + 1] = v;
            pp[b + 1] = pa;
        }
        for (int k = 0; k < NU; ++k) {
            float w = pp[k];
            if (norm) {
                w = w / wsum;
            }
            sel[t * NU + k] = pick[k];
            wts[t * NU + k] = w * scale;
        }
    }
}

// one wave a row: its lanes take 16-value segments of the row in turn, x staged in group memory
template <uint32_t TYPE>
__device__ __forceinline__ float row_dot(const uint8_t * row, const float * xs, int n_in) {
    using D = q4d<TYPE>;
    constexpr int SEGS = D::QK / 16;
    const int lane = threadIdx.x % warpSize;
    float acc = 0.0f;
    for (int sg = lane; sg < n_in / 16; sg += warpSize) {
        const int blk = sg / SEGS, i0 = (sg % SEGS) * 16;
        float v[16];
        D::template run<16>(row + (size_t) blk * D::BYTES, i0, v);
        const float * xx = xs + sg * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc += v[j] * xx[j];
        }
    }
    return warp_sum(acc);
}

// a work-group's rows copied into group memory with wide loads (rows read over the bus become few large reads)
__device__ __forceinline__ void stage_rows(uint8_t * dst, const uint8_t * src, size_t n) {
    if ((((uintptr_t) src) & 3) == 0 && (n & 3) == 0) {
        const uint32_t * s4 = (const uint32_t *) src;
        uint32_t * d4 = (uint32_t *) dst;
        for (size_t i = threadIdx.x; i < n / 4; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < n / 2; i += blockDim.x) {
            ((uint16_t *) dst)[i] = ((const uint16_t *) src)[i];
        }
    }
}

template <uint32_t TYPE>
__global__ void k_moe_up(const uint8_t * const * tab, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
                         const int32_t * sel, int NU, float c, float * u) {
    extern __shared__ float xs[];
    const int slot = blockIdx.y, t = slot / NU;
    const int nr = blockDim.x / warpSize, r0 = blockIdx.x * nr;
    const int rows = min(nr, n_out - r0);
    uint8_t * wb = (uint8_t *) (xs + n_in);
    stage_rows(wb, tab[sel[slot]] + (size_t) r0 * rb, (size_t) rows * rb);
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        xs[i] = x[(size_t) t * ldx + i];
    }
    __syncthreads();
    const int wr = threadIdx.x / warpSize, r = r0 + wr;
    if (wr >= rows) {
        return;
    }
    const float a = row_dot<TYPE>(wb + (size_t) wr * rb, xs, n_in);
    if (threadIdx.x % warpSize == 0) {
        const float th = c > 0.0f ? c * tanhf(a / c) : a;
        const float rl = fmaxf(th, 0.0f);
        u[(size_t) slot * n_out + r] = rl * rl;
    }
}

template <uint32_t TYPE>
__global__ void k_moe_down(const uint8_t * const * tab, uint64_t rb, int n_in, int n_out, const float * u,
                           const int32_t * sel, const float * wts, int NU, float * y) {
    extern __shared__ float xs[];
    const int t = blockIdx.y;
    const int nr = blockDim.x / warpSize, r0 = blockIdx.x * nr;
    const int rows = min(nr, n_out - r0);
    const int wr = threadIdx.x / warpSize, r = r0 + wr;
    uint8_t * wb = (uint8_t *) (xs + n_in);
    float total = 0.0f;
    for (int k = 0; k < NU; ++k) {
        __syncthreads();
        stage_rows(wb, tab[sel[t * NU + k]] + (size_t) r0 * rb, (size_t) rows * rb);
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
            xs[i] = u[(size_t) (t * NU + k) * n_in + i];
        }
        __syncthreads();
        if (wr < rows) {
            const float a = row_dot<TYPE>(wb + (size_t) wr * rb, xs, n_in);
            total += wts[t * NU + k] * a;
        }
    }
    if (r < n_out && threadIdx.x % warpSize == 0) {
        y[(size_t) t * n_out + r] = total;
    }
}

// RPW rows a wave, their (row, segment) pairs dealt over the lanes so that short rows keep every lane busy
template <uint32_t TYPE, int RPW>
__device__ __forceinline__ void rows_dot(const uint8_t * wb, uint64_t rb, const float * xs, int n_in, float (&o)[RPW]) {
    using D = q4d<TYPE>;
    constexpr int SEGS = D::QK / 16;
    const int S = n_in / 16, lane = threadIdx.x % warpSize;
    float acc[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        acc[q] = 0.0f;
    }
    for (int it = lane; it < RPW * S; it += warpSize) {
        const int r = it / S, sg = it - r * S;
        const int blk = sg / SEGS, i0 = (sg % SEGS) * 16;
        float v[16];
        D::template run<16>(wb + (size_t) r * rb + (size_t) blk * D::BYTES, i0, v);
        const float * xx = xs + sg * 16;
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            d += v[j] * xx[j];
        }
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            acc[q] += q == r ? d : 0.0f;
        }
    }
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        o[q] = warp_sum(acc[q]);
    }
}

// the up products at decode: a work-group of 8 waves takes 8 * RPW consecutive rows of one slot's expert
template <uint32_t TYPE, int RPW>
__global__ void k_moe_up2(const uint8_t * const * tab, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
                          const int32_t * sel, int NU, float c, float * u) {
    extern __shared__ float xs[];
    const int slot = blockIdx.y, t = slot / NU;
    const int nw = blockDim.x / warpSize, r0 = blockIdx.x * nw * RPW;
    const int rows = min(nw * RPW, n_out - r0);
    uint8_t * wb = (uint8_t *) (xs + n_in);
    stage_rows(wb, tab[sel[slot]] + (size_t) r0 * rb, (size_t) rows * rb);
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        xs[i] = x[(size_t) t * ldx + i];
    }
    __syncthreads();
    const int w = threadIdx.x / warpSize;
    if (w * RPW >= rows) {
        return;
    }
    float o[RPW];
    rows_dot<TYPE, RPW>(wb + (size_t) w * RPW * rb, rb, xs, n_in, o);
    if (threadIdx.x % warpSize == 0) {
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            const int r = r0 + w * RPW + q;
            if (r < n_out) {
                const float th = c > 0.0f ? c * tanhf(o[q] / c) : o[q];
                const float rl = fmaxf(th, 0.0f);
                u[(size_t) slot * n_out + r] = rl * rl;
            }
        }
    }
}

// ---- the decode experts' fast bodies: Q3_K up and Q4_K down, read straight from memory with 16-byte loads

__device__ __forceinline__ float h2f(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}
__device__ __forceinline__ float wsum(float v) { return warp_sum(v); }

// Q4_K block: d dmin (f16) scales[12] qs[128]: 144 bytes, 16-aligned when rows are
__device__ __forceinline__ void q4k_16(const uint8_t * b, int i0, float (&v)[16]) {
    const int jb = i0 >> 5;
    const uint8_t * sc = b + 4;
    int s, mn;
    if (jb < 4) {
        s = sc[jb] & 63;
        mn = sc[jb + 4] & 63;
    } else {
        s = (sc[jb + 4] & 0xF) | ((sc[jb - 4] >> 6) << 4);
        mn = (sc[jb + 4] >> 4) | ((sc[jb] >> 6) << 4);
    }
    const float d = h2f(*(const uint16_t *) b) * (float) s;
    const float mm = h2f(*(const uint16_t *) (b + 2)) * (float) mn;
    const uint4 q = *(const uint4 *) (b + 16 + 32 * (jb >> 1) + (i0 & 16));
    const int sh = (jb & 1) << 2;
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[4 * w + j] = d * (float) ((qw[w] >> (8 * j + sh)) & 15) - mm;
        }
    }
}

typedef uint4 __attribute__((aligned(2))) u4a2;
__device__ __forceinline__ void q3k_16g(const uint8_t * b, int i0, float (&v)[16]) {
    const int h = i0 >> 7, k = (i0 >> 5) & 3, l0 = i0 & 31;
    const uint4 q = *(const u4a2 *) (b + 32 + 32 * h + l0);
    const uint4 m = *(const u4a2 *) (b + l0);
    const uint8_t * s = b + 96;
    const int si = i0 >> 4;
    const int lo = si < 8 ? (s[si] & 15) : (s[si - 8] >> 4);
    const int up = (s[8 + (si & 3)] >> (2 * (si >> 2))) & 3;
    const float dl = h2f(*(const uint16_t *) (b + 108)) * (float) ((lo | (up << 4)) - 32);
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, mw[4] = {m.x, m.y, m.z, m.w};
    const int hb = 4 * h + k;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q2 = (qw[w] >> (8 * j + 2 * k)) & 3;
            const int hi = (mw[w] >> (8 * j + hb)) & 1;
            v[4 * w + j] = dl * (float) (q2 - (hi ? 0 : 4));
        }
    }
}

// as k_up_q3k2, the (row, segment) pairs dealt evenly over the lanes
template <int ROWS>
__global__ void __launch_bounds__(512) k_up_q3k3(const uint8_t * const * tab, int n_in, int n_out, const float * x,
                                                 int ldx, const int32_t * sel, int NU, float c, float * u) {
    const int t = blockIdx.y, k = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
    const int slot = t * NU + k;
    const int r0 = blockIdx.x * ROWS;
    const uint64_t rb = (uint64_t) (n_in / 256) * 110;
    const int S = n_in / 16;
    const uint8_t * base = tab[sel[slot]] + (uint64_t) r0 * rb;
    const float * xx = x + (size_t) t * ldx;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int it = lane; it < ROWS * S; it += warpSize) {
        const int r = it / S, sg = it - r * S;
        const float4 * x4 = (const float4 *) (xx + sg * 16);
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
        float v[16];
        q3k_16g(base + (uint64_t) r * rb + (sg / 16) * 110, (sg % 16) * 16, v);
        const float d = v[0] * a0.x + v[1] * a0.y + v[2] * a0.z + v[3] * a0.w + v[4] * a1.x + v[5] * a1.y +
                        v[6] * a1.z + v[7] * a1.w + v[8] * a2.x + v[9] * a2.y + v[10] * a2.z + v[11] * a2.w +
                        v[12] * a3.x + v[13] * a3.y + v[14] * a3.z + v[15] * a3.w;
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[q] += q == r ? d : 0.0f;
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) {
            const float th = c > 0.0f ? c * tanhf(o / c) : o;
            const float rl = fmaxf(th, 0.0f);
            u[(size_t) slot * n_out + r0 + q] = rl * rl;
        }
    }
}

// down, Q4_K: a work-group of NU waves takes ROWS rows; wave k the slot k; the slots summed in order at the end
template <int ROWS>
__global__ void __launch_bounds__(512) k_down_q4k2(const uint8_t * const * tab, int n_in, int n_out, const float * u,
                                                   const int32_t * sel, const float * wts, int NU, float * y) {
    __shared__ float part[16][ROWS];
    const int t = blockIdx.y, k = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
    const int r0 = blockIdx.x * ROWS;
    const uint64_t rb = (uint64_t) (n_in / 256) * 144;
    const int S = n_in / 16;
    const uint8_t * base = tab[sel[t * NU + k]];
    const float * uu = u + (size_t) (t * NU + k) * n_in;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int sg = lane; sg < S; sg += warpSize) {
        const float4 * x4 = (const float4 *) (uu + sg * 16);
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            if (r0 + q < n_out) {
                float v[16];
                q4k_16(base + (uint64_t) (r0 + q) * rb + (sg / 16) * 144, (sg % 16) * 16, v);
                acc[q] += v[0] * a0.x + v[1] * a0.y + v[2] * a0.z + v[3] * a0.w + v[4] * a1.x + v[5] * a1.y +
                          v[6] * a1.z + v[7] * a1.w + v[8] * a2.x + v[9] * a2.y + v[10] * a2.z + v[11] * a2.w +
                          v[12] * a3.x + v[13] * a3.y + v[14] * a3.z + v[15] * a3.w;
            }
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0) part[k][q] = wts[t * NU + k] * o;
    }
    __syncthreads();
    if (threadIdx.x < ROWS && r0 + (int) threadIdx.x < n_out) {
        float s = 0.0f;
        for (int j = 0; j < NU; ++j) s += part[j][threadIdx.x];
        y[(size_t) t * n_out + r0 + threadIdx.x] = s;
    }
}

// Signed x Signed int8 dot4 (for Q8_0 and MXFP4 weights, where both activations and weights are signed int8).
__device__ __forceinline__ int dot4_ss(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
      defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx906__) || defined(__gfx908__) || \
      defined(__gfx90a__) || defined(__gfx942__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int sum = c;
    sum += (int) (int8_t) (a & 0xff) * (int) (int8_t) (b & 0xff);
    sum += (int) (int8_t) ((a >> 8) & 0xff) * (int) (int8_t) ((b >> 8) & 0xff);
    sum += (int) (int8_t) ((a >> 16) & 0xff) * (int) (int8_t) ((b >> 16) & 0xff);
    sum += (int) (int8_t) ((a >> 24) & 0xff) * (int) (int8_t) ((b >> 24) & 0xff);
    return sum;
#endif
}

// Unpack 4 MXFP4 nibbles from 4 bytes of w (shifted by sh = 0 or 4) directly into 4 signed int8 weights
// (kvalues_mxfp4: {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}) using hardware v_perm_b32 on AMDGPU.
__device__ __forceinline__ int mxfp4_unpack4_i8(uint32_t w, int sh) {
    const uint32_t nib = (w >> sh) & 0x0f0f0f0fu;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = nib & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, sel);
    const uint32_t neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, sel);
    const uint32_t sb  = (nib >> 3) & 0x01010101u;
    const uint32_t m   = (0x80808080u - sb) ^ 0x80808080u;
    return (int) ((pos & ~m) | (neg & m));
#else
    uint32_t out = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out |= (uint32_t) (uint8_t) kvalues_mxfp4[(nib >> (8 * j)) & 15u] << (8 * j);
    }
    return (int) out;
#endif
}

__device__ __forceinline__ float mxfp4_dot32_i8(nc_gptr_u8 b, int4 xv0, int4 xv1, float dx) {
    const nc_u32x4 qw = *(nc_gptr_u4) (b + 1);
    const uint8_t sc = b[0];
    int acc = 0;
    acc = dot4_ss(xv0.x, mxfp4_unpack4_i8(qw.x, 0), acc);
    acc = dot4_ss(xv0.y, mxfp4_unpack4_i8(qw.y, 0), acc);
    acc = dot4_ss(xv0.z, mxfp4_unpack4_i8(qw.z, 0), acc);
    acc = dot4_ss(xv0.w, mxfp4_unpack4_i8(qw.w, 0), acc);
    acc = dot4_ss(xv1.x, mxfp4_unpack4_i8(qw.x, 4), acc);
    acc = dot4_ss(xv1.y, mxfp4_unpack4_i8(qw.y, 4), acc);
    acc = dot4_ss(xv1.z, mxfp4_unpack4_i8(qw.z, 4), acc);
    acc = dot4_ss(xv1.w, mxfp4_unpack4_i8(qw.w, 4), acc);
    return (q4d_e8m0_half(sc) * dx) * (float) acc;
}

// Fast block_q8_0 quantizer (no xs half-sums needed for symmetric Q8_0 / MXFP4 sdot4 kernels).
__global__ void __launch_bounds__(256) k_quant_q8_only(const float * x, int n, int8_t * xq, float * xd) {
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32;
    if (b * 32 >= n) {
        return;
    }
    const float v = x[b * 32 + l];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor(a, o, 32));
    }
    const float d = a / 127.0f;
    const float inv = d > 0.0f ? (127.0f / a) : 0.0f;
    xq[b * 32 + l] = (int8_t) (int) rintf(v * inv);
    if (l == 0) {
        xd[b] = d;
    }
}

template <int ROWS>
__global__ void __launch_bounds__(512) k_up_mxfp4_i8(const uint8_t * const * tab, int n_in, int n_out,
                                                     const int8_t * xq, const float * xd, const int32_t * sel, int NU,
                                                     float c, float * u) {
    const int t = blockIdx.y, k = wave_id(), lane = threadIdx.x & 31;
    const int slot = t * NU + k;
    const int r0 = blockIdx.x * ROWS;
    const int NB = n_in >> 5;
    const uint32_t rb = __umul24((uint32_t) NB, 17u);
    const nc_gptr_u8 base = (nc_gptr_u8) (tab[sel[slot]] + (uint64_t) r0 * (uint64_t) rb);
    const int8_t * xqt = xq + (size_t) t * n_in;
    const float * xdt = xd + (size_t) t * NB;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    const int total = __mul24(ROWS, NB);
    for (int it = lane; it < total; it += warpSize) {
        // Fast exact division for NB == 24 (LD == 768) avoids quarter-rate 32-bit multiply/div on RDNA2.
        const int r = (NB == 24) ? ((int) (__umul24((uint32_t) it, 1366u) >> 15)) : (it / NB);
        const int blk = it - __mul24(r, NB);
        if (r0 + r >= n_out) break;
        const int4 * x4 = (const int4 *) (xqt + (blk << 5));
        const uint32_t off = __umul24((uint32_t) it, 17u);
        const float d = mxfp4_dot32_i8(base + off, x4[0], x4[1], xdt[blk]);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[q] += q == r ? d : 0.0f;
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) {
            const float th = c > 0.0f ? c * tanhf(o / c) : o;
            const float rl = fmaxf(th, 0.0f);
            u[(size_t) slot * n_out + r0 + q] = rl * rl;
        }
    }
}

template <int ROWS>
__global__ void __launch_bounds__(512) k_down_mxfp4_i8(const uint8_t * const * tab, int n_in, int n_out,
                                                       const int8_t * uq, const float * ud, const int32_t * sel,
                                                       const float * wts, int NU, float * y) {
    __shared__ float part[16][ROWS];
    const int t = blockIdx.y, k = wave_id(), lane = threadIdx.x & 31;
    const int slot = t * NU + k;
    const int r0 = blockIdx.x * ROWS;
    const int NB = n_in >> 5;
    const uint64_t rb = (uint64_t) NB * 17u;
    const nc_gptr_u8 base = (nc_gptr_u8) tab[sel[slot]];
    nc_gptr_u8 row_p[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        row_p[q] = base + (uint64_t) (r0 + q) * rb;
    }
    const int8_t * uqt = uq + (size_t) slot * n_in;
    const float * udt = ud + (size_t) slot * NB;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int blk = lane; blk < NB; blk += warpSize) {
        const int4 * x4 = (const int4 *) (uqt + (blk << 5));
        const int4 xv0 = x4[0], xv1 = x4[1];
        const float dx = udt[blk];
        const uint32_t off = __umul24((uint32_t) blk, 17u);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            if (r0 + q < n_out) {
                acc[q] += mxfp4_dot32_i8(row_p[q] + off, xv0, xv1, dx);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0) part[k][q] = wts[slot] * o;
    }
    __syncthreads();
    if (threadIdx.x < ROWS && r0 + (int) threadIdx.x < n_out) {
        float s = 0.0f;
        for (int j = 0; j < NU; ++j) s += part[j][threadIdx.x];
        y[(size_t) t * n_out + r0 + threadIdx.x] = s;
    }
}

// ---- fast zero-LDS Q8_0 GEMV (T=1) and GEMVN (T=2..8) using hardware sdot4 + scalar-base SGPR row pointers

__device__ __forceinline__ float q8_0_blk_i8(nc_gptr_u8 bp, int4 xv0, int4 xv1, float dx) {
    uint16_t d16;
    __builtin_memcpy(&d16, (const void *) bp, 2);
    const nc_u32x4 q0 = *(nc_gptr_u4) (bp + 2);
    const nc_u32x4 q1 = *(nc_gptr_u4) (bp + 18);
    int acc = 0;
    acc = dot4_ss(xv0.x, (int) q0.x, acc);
    acc = dot4_ss(xv0.y, (int) q0.y, acc);
    acc = dot4_ss(xv0.z, (int) q0.z, acc);
    acc = dot4_ss(xv0.w, (int) q0.w, acc);
    acc = dot4_ss(xv1.x, (int) q1.x, acc);
    acc = dot4_ss(xv1.y, (int) q1.y, acc);
    acc = dot4_ss(xv1.z, (int) q1.z, acc);
    acc = dot4_ss(xv1.w, (int) q1.w, acc);
    return (h2f(d16) * dx) * (float) acc;
}

__device__ __forceinline__ float q8_act(float o, float relu_c) {
    if (relu_c > 0.0f) {
        if (o <= 0.0f) return 0.0f;
        const float th = relu_c * tanhf(o / relu_c);
        return th * th;
    }
    if (relu_c < 0.0f) {
        const float rl = fmaxf(o, 0.0f);
        return rl * rl;
    }
    return o;
}

template <int ROWS>
__global__ void __launch_bounds__(256) k_gemv_q8_0(const uint8_t * w, uint64_t rb, int n_in, int n_out,
                                                   const int8_t * xq, const float * xd, float * y,
                                                   float relu_c, int add_y) {
    const int lane = threadIdx.x & 31, wv = wave_id();
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    nc_gptr_u8 wp[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        wp[q] = (nc_gptr_u8) (w + (uint64_t) (r0 + q) * rb);
    }
    const int NB = n_in >> 5;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int blk = lane; blk < NB; blk += warpSize) {
        const int4 * x4 = (const int4 *) (xq + (blk << 5));
        const int4 xv0 = x4[0], xv1 = x4[1];
        const float dx = xd[blk];
        const uint32_t off = __umul24((uint32_t) blk, 34u);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            if (r0 + q < n_out) {
                acc[q] += q8_0_blk_i8(wp[q] + off, xv0, xv1, dx);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = q8_act(wsum(acc[q]), relu_c);
        if (lane == 0 && r0 + q < n_out) {
            if (add_y) y[r0 + q] += o;
            else       y[r0 + q] = o;
        }
    }
}

// Lane-balanced Q8_0 GEMV for short n_in (NB < 32, e.g. latent_up n_in=768 -> NB=24, ROWS=4 -> exact 3 items/lane).
template <int ROWS>
__global__ void __launch_bounds__(256) k_gemv_q8_0_short(const uint8_t * w, uint64_t rb, int n_in, int n_out,
                                                         const int8_t * xq, const float * xd, float * y,
                                                         float relu_c, int add_y) {
    const int lane = threadIdx.x & 31, wv = wave_id();
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    const int NB = n_in >> 5;
    const nc_gptr_u8 base = (nc_gptr_u8) (w + (uint64_t) r0 * rb);
    const uint32_t rb32 = (uint32_t) rb;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    const int total = __mul24(ROWS, NB);
    for (int it = lane; it < total; it += warpSize) {
        const int r = (NB == 24) ? ((int) (__umul24((uint32_t) it, 1366u) >> 15)) : (it / NB);
        const int blk = it - __mul24(r, NB);
        if (r0 + r >= n_out) break;
        const int4 * x4 = (const int4 *) (xq + (blk << 5));
        const uint32_t off = __umul24((uint32_t) r, rb32) + __umul24((uint32_t) blk, 34u);
        const float d = q8_0_blk_i8(base + off, x4[0], x4[1], xd[blk]);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[q] += (q == r) ? d : 0.0f;
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = q8_act(wsum(acc[q]), relu_c);
        if (lane == 0 && r0 + q < n_out) {
            if (add_y) y[r0 + q] += o;
            else       y[r0 + q] = o;
        }
    }
}

template <int ROWS, int NX>
__global__ void __launch_bounds__(256) k_gemvn_q8_0(const uint8_t * w, uint64_t rb, int n_in, int n_out,
                                                    const int8_t * xq, const float * xd, float * y, int ldy,
                                                    float relu_c, int add_y) {
    const int lane = threadIdx.x & 31, wv = wave_id();
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    nc_gptr_u8 wp[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        wp[q] = (nc_gptr_u8) (w + (uint64_t) (r0 + q) * rb);
    }
    const int NB = n_in >> 5;
    float acc[NX][ROWS];
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[j][q] = 0.0f;
    }
    for (int blk = lane; blk < NB; blk += warpSize) {
        const uint32_t off = __umul24((uint32_t) blk, 34u);
        if constexpr (NX <= 4 && ROWS > 1) {
            int4 xv0[NX], xv1[NX];
            float dx[NX];
#pragma unroll
            for (int j = 0; j < NX; ++j) {
                const int4 * x4 = (const int4 *) (xq + (size_t) j * n_in + (blk << 5));
                xv0[j] = x4[0];
                xv1[j] = x4[1];
                dx[j] = xd[(size_t) j * NB + blk];
            }
#pragma unroll
            for (int q = 0; q < ROWS; ++q) {
                if (r0 + q < n_out) {
                    const nc_gptr_u8 bp = wp[q] + off;
                    uint16_t d16;
                    __builtin_memcpy(&d16, (const void *) bp, 2);
                    const float dw = h2f(d16);
                    const nc_u32x4 q0 = *(nc_gptr_u4) (bp + 2);
                    const nc_u32x4 q1 = *(nc_gptr_u4) (bp + 18);
#pragma unroll
                    for (int j = 0; j < NX; ++j) {
                        int s = 0;
                        s = dot4_ss(xv0[j].x, (int) q0.x, s);
                        s = dot4_ss(xv0[j].y, (int) q0.y, s);
                        s = dot4_ss(xv0[j].z, (int) q0.z, s);
                        s = dot4_ss(xv0[j].w, (int) q0.w, s);
                        s = dot4_ss(xv1[j].x, (int) q1.x, s);
                        s = dot4_ss(xv1[j].y, (int) q1.y, s);
                        s = dot4_ss(xv1[j].z, (int) q1.z, s);
                        s = dot4_ss(xv1[j].w, (int) q1.w, s);
                        acc[j][q] += (dw * dx[j]) * (float) s;
                    }
                }
            }
        } else {
#pragma unroll
            for (int q = 0; q < ROWS; ++q) {
                if (r0 + q < n_out) {
                    const nc_gptr_u8 bp = wp[q] + off;
                    uint16_t d16;
                    __builtin_memcpy(&d16, (const void *) bp, 2);
                    const float dw = h2f(d16);
                    const nc_u32x4 q0 = *(nc_gptr_u4) (bp + 2);
                    const nc_u32x4 q1 = *(nc_gptr_u4) (bp + 18);
#pragma unroll
                    for (int j = 0; j < NX; ++j) {
                        const int4 * x4 = (const int4 *) (xq + (size_t) j * n_in + (blk << 5));
                        const int4 xv0 = x4[0], xv1 = x4[1];
                        int s = 0;
                        s = dot4_ss(xv0.x, (int) q0.x, s);
                        s = dot4_ss(xv0.y, (int) q0.y, s);
                        s = dot4_ss(xv0.z, (int) q0.z, s);
                        s = dot4_ss(xv0.w, (int) q0.w, s);
                        s = dot4_ss(xv1.x, (int) q1.x, s);
                        s = dot4_ss(xv1.y, (int) q1.y, s);
                        s = dot4_ss(xv1.z, (int) q1.z, s);
                        s = dot4_ss(xv1.w, (int) q1.w, s);
                        acc[j][q] += (dw * xd[(size_t) j * NB + blk]) * (float) s;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            const float o = q8_act(wsum(acc[j][q]), relu_c);
            if (lane == 0 && r0 + q < n_out) {
                float & dst = y[(size_t) j * ldy + r0 + q];
                if (add_y) dst += o;
                else       dst = o;
            }
        }
    }
}

template <int ROWS, int NX>
__global__ void __launch_bounds__(256) k_gemvn_q8_0_short(const uint8_t * w, uint64_t rb, int n_in, int n_out,
                                                          const int8_t * xq, const float * xd, float * y, int ldy,
                                                          float relu_c, int add_y) {
    const int lane = threadIdx.x & 31, wv = wave_id();
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    const int NB = n_in >> 5;
    const nc_gptr_u8 base = (nc_gptr_u8) (w + (uint64_t) r0 * rb);
    const uint32_t rb32 = (uint32_t) rb;
    float acc[NX][ROWS];
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[j][q] = 0.0f;
    }
    const int total = __mul24(ROWS, NB);
    for (int it = lane; it < total; it += warpSize) {
        const int r = (NB == 24) ? ((int) (__umul24((uint32_t) it, 1366u) >> 15)) : (it / NB);
        const int blk = it - __mul24(r, NB);
        if (r0 + r >= n_out) break;
        const nc_gptr_u8 bp = base + __umul24((uint32_t) r, rb32) + __umul24((uint32_t) blk, 34u);
        uint16_t d16;
        __builtin_memcpy(&d16, (const void *) bp, 2);
        const float dw = h2f(d16);
        const nc_u32x4 q0 = *(nc_gptr_u4) (bp + 2);
        const nc_u32x4 q1 = *(nc_gptr_u4) (bp + 18);
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int4 * x4 = (const int4 *) (xq + (size_t) j * n_in + (blk << 5));
            const int4 xv0 = x4[0], xv1 = x4[1];
            int s = 0;
            s = dot4_ss(xv0.x, (int) q0.x, s);
            s = dot4_ss(xv0.y, (int) q0.y, s);
            s = dot4_ss(xv0.z, (int) q0.z, s);
            s = dot4_ss(xv0.w, (int) q0.w, s);
            s = dot4_ss(xv1.x, (int) q1.x, s);
            s = dot4_ss(xv1.y, (int) q1.y, s);
            s = dot4_ss(xv1.z, (int) q1.z, s);
            s = dot4_ss(xv1.w, (int) q1.w, s);
            const float d = (dw * xd[(size_t) j * NB + blk]) * (float) s;
#pragma unroll
            for (int q = 0; q < ROWS; ++q) acc[j][q] += (q == r) ? d : 0.0f;
        }
    }
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            const float o = q8_act(wsum(acc[j][q]), relu_c);
            if (lane == 0 && r0 + q < n_out) {
                float & dst = y[(size_t) j * ldy + r0 + q];
                if (add_y) dst += o;
                else       dst = o;
            }
        }
    }
}

// ---- fused multi-output Q8_0 GEMV/GEMVN (e.g. all 6 GDP projections or 4 MQA projections in one launch)

template <int ROWS>
__global__ void __launch_bounds__(256) k_gemv_q8_0_pack(const q8_pack_desc d, const int8_t * xq, const float * xd) {
    const int lane = threadIdx.x & 31, wv = wave_id();
    const int g0 = (blockIdx.x * (blockDim.x >> 5) + wv) * ROWS;
    const int tot = d.row_off[d.n_mats];
    if (g0 >= tot) {
        return;
    }
    nc_gptr_u8 wp[ROWS];
    float * yp[ROWS];
    bool live[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const int gr = g0 + q;
        live[q] = gr < tot;
        wp[q] = nullptr;
        yp[q] = nullptr;
        if (live[q]) {
            int m = 0;
            while (m + 1 < d.n_mats && gr >= d.row_off[m + 1]) ++m;
            const int lr = gr - d.row_off[m];
            wp[q] = (nc_gptr_u8) (d.w[m] + (uint64_t) lr * d.rb);
            yp[q] = d.y[m] + lr;
        }
    }
    const int NB = d.n_in >> 5;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int blk = lane; blk < NB; blk += warpSize) {
        const int4 * x4 = (const int4 *) (xq + (blk << 5));
        const int4 xv0 = x4[0], xv1 = x4[1];
        const float dx = xd[blk];
        const uint32_t off = __umul24((uint32_t) blk, 34u);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            if (live[q]) {
                acc[q] += q8_0_blk_i8(wp[q] + off, xv0, xv1, dx);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && live[q]) {
            *yp[q] = o;
        }
    }
}

template <int ROWS, int NX>
__global__ void __launch_bounds__(256) k_gemvn_q8_0_pack(const q8_pack_desc d, const int8_t * xq, const float * xd) {
    const int lane = threadIdx.x & 31, wv = wave_id();
    const int g0 = (blockIdx.x * (blockDim.x >> 5) + wv) * ROWS;
    const int tot = d.row_off[d.n_mats];
    if (g0 >= tot) {
        return;
    }
    nc_gptr_u8 wp[ROWS];
    float * yp[ROWS];
    int ldy[ROWS];
    bool live[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const int gr = g0 + q;
        live[q] = gr < tot;
        wp[q] = nullptr;
        yp[q] = nullptr;
        ldy[q] = 0;
        if (live[q]) {
            int m = 0;
            while (m + 1 < d.n_mats && gr >= d.row_off[m + 1]) ++m;
            const int lr = gr - d.row_off[m];
            wp[q] = (nc_gptr_u8) (d.w[m] + (uint64_t) lr * d.rb);
            yp[q] = d.y[m] + lr;
            ldy[q] = d.ldy[m];
        }
    }
    const int NB = d.n_in >> 5;
    float acc[NX][ROWS];
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[j][q] = 0.0f;
    }
    for (int blk = lane; blk < NB; blk += warpSize) {
        const uint32_t off = __umul24((uint32_t) blk, 34u);
        if constexpr (NX <= 4 && ROWS > 1) {
            int4 xv0[NX], xv1[NX];
            float dx[NX];
#pragma unroll
            for (int j = 0; j < NX; ++j) {
                const int4 * x4 = (const int4 *) (xq + (size_t) j * d.n_in + (blk << 5));
                xv0[j] = x4[0];
                xv1[j] = x4[1];
                dx[j] = xd[(size_t) j * NB + blk];
            }
#pragma unroll
            for (int q = 0; q < ROWS; ++q) {
                if (live[q]) {
                    const nc_gptr_u8 bp = wp[q] + off;
                    uint16_t d16;
                    __builtin_memcpy(&d16, (const void *) bp, 2);
                    const float dw = h2f(d16);
                    const nc_u32x4 q0 = *(nc_gptr_u4) (bp + 2);
                    const nc_u32x4 q1 = *(nc_gptr_u4) (bp + 18);
#pragma unroll
                    for (int j = 0; j < NX; ++j) {
                        int s = 0;
                        s = dot4_ss(xv0[j].x, (int) q0.x, s);
                        s = dot4_ss(xv0[j].y, (int) q0.y, s);
                        s = dot4_ss(xv0[j].z, (int) q0.z, s);
                        s = dot4_ss(xv0[j].w, (int) q0.w, s);
                        s = dot4_ss(xv1[j].x, (int) q1.x, s);
                        s = dot4_ss(xv1[j].y, (int) q1.y, s);
                        s = dot4_ss(xv1[j].z, (int) q1.z, s);
                        s = dot4_ss(xv1[j].w, (int) q1.w, s);
                        acc[j][q] += (dw * dx[j]) * (float) s;
                    }
                }
            }
        } else {
#pragma unroll
            for (int q = 0; q < ROWS; ++q) {
                if (live[q]) {
                    const nc_gptr_u8 bp = wp[q] + off;
                    uint16_t d16;
                    __builtin_memcpy(&d16, (const void *) bp, 2);
                    const float dw = h2f(d16);
                    const nc_u32x4 q0 = *(nc_gptr_u4) (bp + 2);
                    const nc_u32x4 q1 = *(nc_gptr_u4) (bp + 18);
#pragma unroll
                    for (int j = 0; j < NX; ++j) {
                        const int4 * x4 = (const int4 *) (xq + (size_t) j * d.n_in + (blk << 5));
                        const int4 xv0 = x4[0], xv1 = x4[1];
                        int s = 0;
                        s = dot4_ss(xv0.x, (int) q0.x, s);
                        s = dot4_ss(xv0.y, (int) q0.y, s);
                        s = dot4_ss(xv0.z, (int) q0.z, s);
                        s = dot4_ss(xv0.w, (int) q0.w, s);
                        s = dot4_ss(xv1.x, (int) q1.x, s);
                        s = dot4_ss(xv1.y, (int) q1.y, s);
                        s = dot4_ss(xv1.z, (int) q1.z, s);
                        s = dot4_ss(xv1.w, (int) q1.w, s);
                        acc[j][q] += (dw * xd[(size_t) j * NB + blk]) * (float) s;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            const float o = wsum(acc[j][q]);
            if (lane == 0 && live[q]) {
                yp[q][(size_t) j * ldy[q]] = o;
            }
        }
    }
}

// ---- tiled sdot4 Q8_0 prefill GEMMs (128x64 ping-pong ds_read_b128 primary + 64x64 small-M fallback)

__global__ void __launch_bounds__(256) k_gemm_q8_0_sdot4(const uint8_t * w, uint64_t rb, int n_in, int n_out,
                                                         const int8_t * xq, const float * xd, int tn, float * y,
                                                         int ldy, float relu_c, int add_y) {
    __shared__ int32_t smW[64][9];
    __shared__ float   smWd[64];
    __shared__ int32_t smX[64][9];
    __shared__ float   smXd[64];

    const int tid = threadIdx.x;
    const int lr = tid >> 2, lk = tid & 3;
    const int tr = tid >> 4, tc = tid & 15;
    const int r_blk = blockIdx.x * 64;
    const int c_blk = blockIdx.y * 64;
    const int NB = n_in >> 5;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int gr_ld = r_blk + lr;
    const int gc_ld = c_blk + lr;
    const nc_gptr_u8 w_row = gr_ld < n_out ? (nc_gptr_u8) (w + (uint64_t) gr_ld * rb) : nullptr;
    const int8_t *  x_row = gc_ld < tn ? (xq + (size_t) gc_ld * n_in) : nullptr;
    const float *   xd_row = gc_ld < tn ? (xd + (size_t) gc_ld * NB) : nullptr;

    for (int blk = 0; blk < NB; ++blk) {
        if (w_row) {
            const nc_gptr_u8 bp = w_row + __umul24((uint32_t) blk, 34u);
            const nc_u32x2 vv = nc_ld_u2(bp + 2 + 8 * lk);
            smW[lr][2 * lk] = (int32_t) vv.x;
            smW[lr][2 * lk + 1] = (int32_t) vv.y;
            if (lk == 0) smWd[lr] = h2f(nc_ld_u16(bp));
        } else {
            smW[lr][2 * lk] = 0;
            smW[lr][2 * lk + 1] = 0;
            if (lk == 0) smWd[lr] = 0.0f;
        }
        if (x_row) {
            const int2 xv = *(const int2 *) (x_row + blk * 32 + 8 * lk);
            smX[lr][2 * lk] = xv.x;
            smX[lr][2 * lk + 1] = xv.y;
            if (lk == 0) smXd[lr] = xd_row[blk];
        } else {
            smX[lr][2 * lk] = 0;
            smX[lr][2 * lk + 1] = 0;
            if (lk == 0) smXd[lr] = 0.0f;
        }
        __syncthreads();

        int s[4][4] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int w0 = smW[tr * 4 + 0][k], w1 = smW[tr * 4 + 1][k], w2 = smW[tr * 4 + 2][k], w3 = smW[tr * 4 + 3][k];
            const int x0 = smX[tc * 4 + 0][k], x1 = smX[tc * 4 + 1][k], x2 = smX[tc * 4 + 2][k], x3 = smX[tc * 4 + 3][k];
            s[0][0] = dot4_ss(w0, x0, s[0][0]); s[0][1] = dot4_ss(w0, x1, s[0][1]); s[0][2] = dot4_ss(w0, x2, s[0][2]); s[0][3] = dot4_ss(w0, x3, s[0][3]);
            s[1][0] = dot4_ss(w1, x0, s[1][0]); s[1][1] = dot4_ss(w1, x1, s[1][1]); s[1][2] = dot4_ss(w1, x2, s[1][2]); s[1][3] = dot4_ss(w1, x3, s[1][3]);
            s[2][0] = dot4_ss(w2, x0, s[2][0]); s[2][1] = dot4_ss(w2, x1, s[2][1]); s[2][2] = dot4_ss(w2, x2, s[2][2]); s[2][3] = dot4_ss(w2, x3, s[2][3]);
            s[3][0] = dot4_ss(w3, x0, s[3][0]); s[3][1] = dot4_ss(w3, x1, s[3][1]); s[3][2] = dot4_ss(w3, x2, s[3][2]); s[3][3] = dot4_ss(w3, x3, s[3][3]);
        }
        const float wd0 = smWd[tr * 4 + 0], wd1 = smWd[tr * 4 + 1], wd2 = smWd[tr * 4 + 2], wd3 = smWd[tr * 4 + 3];
        const float xd0 = smXd[tc * 4 + 0], xd1 = smXd[tc * 4 + 1], xd2 = smXd[tc * 4 + 2], xd3 = smXd[tc * 4 + 3];
        acc[0][0] = fmaf(wd0 * xd0, (float) s[0][0], acc[0][0]); acc[0][1] = fmaf(wd0 * xd1, (float) s[0][1], acc[0][1]);
        acc[0][2] = fmaf(wd0 * xd2, (float) s[0][2], acc[0][2]); acc[0][3] = fmaf(wd0 * xd3, (float) s[0][3], acc[0][3]);
        acc[1][0] = fmaf(wd1 * xd0, (float) s[1][0], acc[1][0]); acc[1][1] = fmaf(wd1 * xd1, (float) s[1][1], acc[1][1]);
        acc[1][2] = fmaf(wd1 * xd2, (float) s[1][2], acc[1][2]); acc[1][3] = fmaf(wd1 * xd3, (float) s[1][3], acc[1][3]);
        acc[2][0] = fmaf(wd2 * xd0, (float) s[2][0], acc[2][0]); acc[2][1] = fmaf(wd2 * xd1, (float) s[2][1], acc[2][1]);
        acc[2][2] = fmaf(wd2 * xd2, (float) s[2][2], acc[2][2]); acc[2][3] = fmaf(wd2 * xd3, (float) s[2][3], acc[2][3]);
        acc[3][0] = fmaf(wd3 * xd0, (float) s[3][0], acc[3][0]); acc[3][1] = fmaf(wd3 * xd1, (float) s[3][1], acc[3][1]);
        acc[3][2] = fmaf(wd3 * xd2, (float) s[3][2], acc[3][2]); acc[3][3] = fmaf(wd3 * xd3, (float) s[3][3], acc[3][3]);
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gc = c_blk + tc * 4 + j;
        if (gc < tn) {
            float * dst = y + (size_t) gc * ldy + r_blk + tr * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (r_blk + tr * 4 + i < n_out) {
                    const float o = q8_act(acc[i][j], relu_c);
                    if (add_y) dst[i] += o;
                    else       dst[i] = o;
                }
            }
        }
    }
}

// High-TOPS RDNA 2 128x64 sdot4 Q8_0 GEMM: conflict-free wave32 + XOR-swizzled ping-pong LDS (13.8 KiB) + ds_read_b128.
__global__ void __launch_bounds__(256) k_gemm_q8_0_128x64(const uint8_t * __restrict__ w, uint64_t rb, int n_in,
                                                          int n_out, const int8_t * __restrict__ xq,
                                                          const float * __restrict__ xd, int tn, float * __restrict__ y,
                                                          int ldy, float relu_c, int add_y) {
    __shared__ int32_t smW[2][8][128];
    __shared__ float   smWd[2][128];
    __shared__ int32_t smX[2][8][64];
    __shared__ float   smXd[2][64];

    const int tid = threadIdx.x;
    const int wv = wave_id(), lane = tid & 31;
    const int tr = (wv & 3) * 4 + (lane & 3);   // 4 distinct tr per wave -> 0 bank conflicts on smW ds_read_b128
    const int tc = (wv >> 2) * 8 + (lane >> 2); // 8 distinct tc per wave -> 0 bank conflicts on smX ds_read_b128
    const int lr = tid >> 1, lhalf = tid & 1;   // 128 rows x 2 halves of 16 bytes
    const int lc = tid >> 2, lk = tid & 3;      // 64 cols x 4 chunks of 8 bytes
    const int lr_sw = lr ^ (lhalf << 2);        // XOR swizzle eliminates 2-way smW write conflict
    const int lc_sw = lc ^ (lk << 2);           // XOR swizzle eliminates 4-way smX write conflict
    const int r_blk = blockIdx.x * 128;
    const int c_blk = blockIdx.y * 64;
    const int NB = n_in >> 5;

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int gr_ld = r_blk + lr;
    const int gc_ld = c_blk + lc;
    const nc_gptr_u8 w_row = gr_ld < n_out ? (nc_gptr_u8) (w + (uint64_t) gr_ld * rb) : nullptr;
    const int8_t * x_row = gc_ld < tn ? (xq + (size_t) gc_ld * n_in) : nullptr;
    const float * xd_row = gc_ld < tn ? (xd + (size_t) gc_ld * NB) : nullptr;

    // Prefetch blk = 0 into buf = 0
    {
        if (w_row) {
            const nc_u32x4 qq = nc_ld_u4(w_row + 2 + 16 * lhalf);
            smW[0][4 * lhalf + 0][lr_sw] = (int32_t) qq.x;
            smW[0][4 * lhalf + 1][lr_sw] = (int32_t) qq.y;
            smW[0][4 * lhalf + 2][lr_sw] = (int32_t) qq.z;
            smW[0][4 * lhalf + 3][lr_sw] = (int32_t) qq.w;
            if (lhalf == 0) smWd[0][lr] = h2f(nc_ld_u16(w_row));
        } else {
            smW[0][4 * lhalf + 0][lr_sw] = 0; smW[0][4 * lhalf + 1][lr_sw] = 0;
            smW[0][4 * lhalf + 2][lr_sw] = 0; smW[0][4 * lhalf + 3][lr_sw] = 0;
            if (lhalf == 0) smWd[0][lr] = 0.0f;
        }
        if (x_row) {
            const int2 xv = *(const int2 *) (x_row + 8 * lk);
            smX[0][2 * lk + 0][lc_sw] = xv.x;
            smX[0][2 * lk + 1][lc_sw] = xv.y;
            if (lk == 0) smXd[0][lc] = xd_row[0];
        } else {
            smX[0][2 * lk + 0][lc_sw] = 0; smX[0][2 * lk + 1][lc_sw] = 0;
            if (lk == 0) smXd[0][lc] = 0.0f;
        }
    }
    __syncthreads();

    int cur = 0;
    for (int blk = 0; blk < NB; ++blk) {
        const int nxt = cur ^ 1;
        nc_u32x4 qq_n = {0, 0, 0, 0};
        uint16_t d16_n = 0;
        int2 xv_n = {0, 0};
        float xd_n = 0.0f;
        if (blk + 1 < NB) {
            if (w_row) {
                const nc_gptr_u8 bp = w_row + __umul24((uint32_t) (blk + 1), 34u);
                qq_n = nc_ld_u4(bp + 2 + 16 * lhalf);
                if (lhalf == 0) d16_n = nc_ld_u16(bp);
            }
            if (x_row) {
                xv_n = *(const int2 *) (x_row + (blk + 1) * 32 + 8 * lk);
                if (lk == 0) xd_n = xd_row[blk + 1];
            }
        }

        int s[8][4] = {};
#pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            const int wsw = (k >> 2) << 2;
            const int xsw = (k >> 1) << 2;
            const int4 wa = *(const int4 *) (&smW[cur][k][(tr * 8) ^ wsw]);
            const int4 wb = *(const int4 *) (&smW[cur][k][(tr * 8 + 4) ^ wsw]);
            const int4 xv = *(const int4 *) (&smX[cur][k][(tc * 4) ^ xsw]);
            s[0][0] = dot4_ss(wa.x, xv.x, s[0][0]); s[0][1] = dot4_ss(wa.x, xv.y, s[0][1]); s[0][2] = dot4_ss(wa.x, xv.z, s[0][2]); s[0][3] = dot4_ss(wa.x, xv.w, s[0][3]);
            s[1][0] = dot4_ss(wa.y, xv.x, s[1][0]); s[1][1] = dot4_ss(wa.y, xv.y, s[1][1]); s[1][2] = dot4_ss(wa.y, xv.z, s[1][2]); s[1][3] = dot4_ss(wa.y, xv.w, s[1][3]);
            s[2][0] = dot4_ss(wa.z, xv.x, s[2][0]); s[2][1] = dot4_ss(wa.z, xv.y, s[2][1]); s[2][2] = dot4_ss(wa.z, xv.z, s[2][2]); s[2][3] = dot4_ss(wa.z, xv.w, s[2][3]);
            s[3][0] = dot4_ss(wa.w, xv.x, s[3][0]); s[3][1] = dot4_ss(wa.w, xv.y, s[3][1]); s[3][2] = dot4_ss(wa.w, xv.z, s[3][2]); s[3][3] = dot4_ss(wa.w, xv.w, s[3][3]);
            s[4][0] = dot4_ss(wb.x, xv.x, s[4][0]); s[4][1] = dot4_ss(wb.x, xv.y, s[4][1]); s[4][2] = dot4_ss(wb.x, xv.z, s[4][2]); s[4][3] = dot4_ss(wb.x, xv.w, s[4][3]);
            s[5][0] = dot4_ss(wb.y, xv.x, s[5][0]); s[5][1] = dot4_ss(wb.y, xv.y, s[5][1]); s[5][2] = dot4_ss(wb.y, xv.z, s[5][2]); s[5][3] = dot4_ss(wb.y, xv.w, s[5][3]);
            s[6][0] = dot4_ss(wb.z, xv.x, s[6][0]); s[6][1] = dot4_ss(wb.z, xv.y, s[6][1]); s[6][2] = dot4_ss(wb.z, xv.z, s[6][2]); s[6][3] = dot4_ss(wb.z, xv.w, s[6][3]);
            s[7][0] = dot4_ss(wb.w, xv.x, s[7][0]); s[7][1] = dot4_ss(wb.w, xv.y, s[7][1]); s[7][2] = dot4_ss(wb.w, xv.z, s[7][2]); s[7][3] = dot4_ss(wb.w, xv.w, s[7][3]);
        }
        const float4 wda = *(const float4 *) (&smWd[cur][tr * 8]);
        const float4 wdb = *(const float4 *) (&smWd[cur][tr * 8 + 4]);
        const float4 xda = *(const float4 *) (&smXd[cur][tc * 4]);
        const float wd[8] = {wda.x, wda.y, wda.z, wda.w, wdb.x, wdb.y, wdb.z, wdb.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wi = wd[i];
            acc[i][0] = fmaf(wi * xda.x, (float) s[i][0], acc[i][0]);
            acc[i][1] = fmaf(wi * xda.y, (float) s[i][1], acc[i][1]);
            acc[i][2] = fmaf(wi * xda.z, (float) s[i][2], acc[i][2]);
            acc[i][3] = fmaf(wi * xda.w, (float) s[i][3], acc[i][3]);
        }

        if (blk + 1 < NB) {
            if (w_row) {
                smW[nxt][4 * lhalf + 0][lr_sw] = (int32_t) qq_n.x;
                smW[nxt][4 * lhalf + 1][lr_sw] = (int32_t) qq_n.y;
                smW[nxt][4 * lhalf + 2][lr_sw] = (int32_t) qq_n.z;
                smW[nxt][4 * lhalf + 3][lr_sw] = (int32_t) qq_n.w;
                if (lhalf == 0) smWd[nxt][lr] = h2f(d16_n);
            } else {
                smW[nxt][4 * lhalf + 0][lr_sw] = 0; smW[nxt][4 * lhalf + 1][lr_sw] = 0;
                smW[nxt][4 * lhalf + 2][lr_sw] = 0; smW[nxt][4 * lhalf + 3][lr_sw] = 0;
                if (lhalf == 0) smWd[nxt][lr] = 0.0f;
            }
            if (x_row) {
                smX[nxt][2 * lk + 0][lc_sw] = xv_n.x;
                smX[nxt][2 * lk + 1][lc_sw] = xv_n.y;
                if (lk == 0) smXd[nxt][lc] = xd_n;
            } else {
                smX[nxt][2 * lk + 0][lc_sw] = 0; smX[nxt][2 * lk + 1][lc_sw] = 0;
                if (lk == 0) smXd[nxt][lc] = 0.0f;
            }
            __syncthreads();
            cur = nxt;
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gc = c_blk + tc * 4 + j;
        if (gc < tn) {
            float * dst = y + (size_t) gc * ldy + r_blk + tr * 8;
            if (!add_y && relu_c == 0.0f && r_blk + tr * 8 + 7 < n_out && (ldy & 3) == 0 && ((((uintptr_t) dst) & 15) == 0)) {
                *(float4 *) (dst)     = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                *(float4 *) (dst + 4) = make_float4(acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (r_blk + tr * 8 + i < n_out) {
                        const float o = q8_act(acc[i][j], relu_c);
                        if (add_y) dst[i] += o;
                        else       dst[i] = o;
                    }
                }
            }
        }
    }
}

// k_gemm_q8_0_128x64 with two Q8_0 blocks a stage (68 bytes a row: dword-aligned at every stage, read as dwords and
// realigned in registers - the one-block stage's 16-byte reads at 2-byte offsets are unaligned half the time), half
// the barriers. The same products in the same order: bit-identical to it. Needs an even block count.
__global__ void __launch_bounds__(256) k_gemm_q8_0_128x64_k2(const uint8_t * __restrict__ w, uint64_t rb, int n_in,
                                                             int n_out, const int8_t * __restrict__ xq,
                                                             const float * __restrict__ xd, int tn,
                                                             float * __restrict__ y, int ldy, float relu_c, int add_y) {
    __shared__ int32_t smW[2][16][128];
    __shared__ float   smWd[2][2][128];
    __shared__ int32_t smX[2][16][64];
    __shared__ float   smXd[2][2][64];

    const int tid = threadIdx.x;
    const int wv = wave_id(), lane = tid & 31;
    const int tr = (wv & 3) * 4 + (lane & 3);
    const int tc = (wv >> 2) * 8 + (lane >> 2);
    const int lr = tid >> 1, lh = tid & 1;       // 128 rows x 2 halves (block A, block B)
    const int lc = tid >> 2, l4 = tid & 3;       // 64 cols x 4 chunks of 16 bytes
    const int lr_sw = lr ^ (lh << 4);
    const int lc_sw = lc ^ (l4 << 3);
    const int r_blk = blockIdx.x * 128;
    const int c_blk = blockIdx.y * 64;
    const int NS = n_in >> 6;  // stages of two blocks

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int gr_ld = r_blk + lr;
    const int gc_ld = c_blk + lc;
    const uint32_t * w_row = gr_ld < n_out ? (const uint32_t *) (w + (uint64_t) gr_ld * rb) : nullptr;
    const int8_t * x_row = gc_ld < tn ? (xq + (size_t) gc_ld * n_in) : nullptr;
    const float * xd_row = gc_ld < tn ? (xd + (size_t) gc_ld * (n_in >> 5)) : nullptr;

    // a stage's loads: half 0 of a row the dwords 0..8 (block A: its scale, its quants 2 bytes in), half 1 the
    // dwords 8..16 (block B: its scale the high half of dword 8, its quants dwords 9..16)
    uint32_t d[9];
    int4 xv4;
    float xdv;
    auto load = [&](int st) {
        if (w_row) {
            const uint32_t * p = w_row + 17 * st + 8 * lh;
#pragma unroll
            for (int i = 0; i < 9; ++i) d[i] = p[i];
        } else {
#pragma unroll
            for (int i = 0; i < 9; ++i) d[i] = 0;
        }
        if (x_row) {
            xv4 = *(const int4 *) (x_row + st * 64 + 16 * l4);
            xdv = (l4 < 2) ? xd_row[2 * st + l4] : 0.0f;
        } else {
            xv4 = make_int4(0, 0, 0, 0);
            xdv = 0.0f;
        }
    };
    auto store = [&](int b) {
        if (lh == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) smW[b][i][lr_sw] = (int32_t) __builtin_amdgcn_alignbit(d[i + 1], d[i], 16);
            smWd[b][0][lr] = w_row ? h2f((uint16_t) (d[0] & 0xffffu)) : 0.0f;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) smW[b][8 + i][lr_sw] = (int32_t) d[i + 1];
            smWd[b][1][lr] = w_row ? h2f((uint16_t) (d[0] >> 16)) : 0.0f;
        }
        smX[b][4 * l4 + 0][lc_sw] = xv4.x;
        smX[b][4 * l4 + 1][lc_sw] = xv4.y;
        smX[b][4 * l4 + 2][lc_sw] = xv4.z;
        smX[b][4 * l4 + 3][lc_sw] = xv4.w;
        if (l4 < 2) smXd[b][l4][lc] = xdv;
    };

    load(0);
    store(0);
    __syncthreads();

    int cur = 0;
    for (int st = 0; st < NS; ++st) {
        const int nxt = cur ^ 1;
        if (st + 1 < NS) {
            load(st + 1);
        }
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            int s[8][4] = {};
#pragma unroll 2
            for (int kk = 0; kk < 8; ++kk) {
                const int k = 8 * hb + kk;
                const int wsw = hb << 4;
                const int xsw = (k >> 2) << 3;
                const int4 wa = *(const int4 *) (&smW[cur][k][(tr * 8) ^ wsw]);
                const int4 wb = *(const int4 *) (&smW[cur][k][(tr * 8 + 4) ^ wsw]);
                const int4 xv = *(const int4 *) (&smX[cur][k][(tc * 4) ^ xsw]);
                s[0][0] = dot4_ss(wa.x, xv.x, s[0][0]); s[0][1] = dot4_ss(wa.x, xv.y, s[0][1]); s[0][2] = dot4_ss(wa.x, xv.z, s[0][2]); s[0][3] = dot4_ss(wa.x, xv.w, s[0][3]);
                s[1][0] = dot4_ss(wa.y, xv.x, s[1][0]); s[1][1] = dot4_ss(wa.y, xv.y, s[1][1]); s[1][2] = dot4_ss(wa.y, xv.z, s[1][2]); s[1][3] = dot4_ss(wa.y, xv.w, s[1][3]);
                s[2][0] = dot4_ss(wa.z, xv.x, s[2][0]); s[2][1] = dot4_ss(wa.z, xv.y, s[2][1]); s[2][2] = dot4_ss(wa.z, xv.z, s[2][2]); s[2][3] = dot4_ss(wa.z, xv.w, s[2][3]);
                s[3][0] = dot4_ss(wa.w, xv.x, s[3][0]); s[3][1] = dot4_ss(wa.w, xv.y, s[3][1]); s[3][2] = dot4_ss(wa.w, xv.z, s[3][2]); s[3][3] = dot4_ss(wa.w, xv.w, s[3][3]);
                s[4][0] = dot4_ss(wb.x, xv.x, s[4][0]); s[4][1] = dot4_ss(wb.x, xv.y, s[4][1]); s[4][2] = dot4_ss(wb.x, xv.z, s[4][2]); s[4][3] = dot4_ss(wb.x, xv.w, s[4][3]);
                s[5][0] = dot4_ss(wb.y, xv.x, s[5][0]); s[5][1] = dot4_ss(wb.y, xv.y, s[5][1]); s[5][2] = dot4_ss(wb.y, xv.z, s[5][2]); s[5][3] = dot4_ss(wb.y, xv.w, s[5][3]);
                s[6][0] = dot4_ss(wb.z, xv.x, s[6][0]); s[6][1] = dot4_ss(wb.z, xv.y, s[6][1]); s[6][2] = dot4_ss(wb.z, xv.z, s[6][2]); s[6][3] = dot4_ss(wb.z, xv.w, s[6][3]);
                s[7][0] = dot4_ss(wb.w, xv.x, s[7][0]); s[7][1] = dot4_ss(wb.w, xv.y, s[7][1]); s[7][2] = dot4_ss(wb.w, xv.z, s[7][2]); s[7][3] = dot4_ss(wb.w, xv.w, s[7][3]);
            }
            const float4 wda = *(const float4 *) (&smWd[cur][hb][tr * 8]);
            const float4 wdb = *(const float4 *) (&smWd[cur][hb][tr * 8 + 4]);
            const float4 xda = *(const float4 *) (&smXd[cur][hb][tc * 4]);
            const float wd[8] = {wda.x, wda.y, wda.z, wda.w, wdb.x, wdb.y, wdb.z, wdb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float wi = wd[i];
                acc[i][0] = fmaf(wi * xda.x, (float) s[i][0], acc[i][0]);
                acc[i][1] = fmaf(wi * xda.y, (float) s[i][1], acc[i][1]);
                acc[i][2] = fmaf(wi * xda.z, (float) s[i][2], acc[i][2]);
                acc[i][3] = fmaf(wi * xda.w, (float) s[i][3], acc[i][3]);
            }
        }
        if (st + 1 < NS) {
            store(nxt);
            __syncthreads();
            cur = nxt;
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gc = c_blk + tc * 4 + j;
        if (gc < tn) {
            float * dst = y + (size_t) gc * ldy + r_blk + tr * 8;
            if (!add_y && relu_c == 0.0f && r_blk + tr * 8 + 7 < n_out && (ldy & 3) == 0 && ((((uintptr_t) dst) & 15) == 0)) {
                *(float4 *) (dst)     = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                *(float4 *) (dst + 4) = make_float4(acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (r_blk + tr * 8 + i < n_out) {
                        const float o = q8_act(acc[i][j], relu_c);
                        if (add_y) dst[i] += o;
                        else       dst[i] = o;
                    }
                }
            }
        }
    }
}

// Pure-FP32 exact tiled 128x64 SGEMM (conflict-free wave32 + XOR-swizzled ping-pong LDS, 8x4 micro-tile).
__global__ void __launch_bounds__(256) k_gemm_f32_128x64(const float * __restrict__ W, int K, int M,
                                                         const float * __restrict__ X, int ldx, int N,
                                                         float * __restrict__ Y, int ldy) {
    constexpr int BM = 128, BN = 64, BK = 16;
    __shared__ float smW[2][BK][BM];
    __shared__ float smX[2][BK][BN];

    const int tid = threadIdx.x;
    const int wv = wave_id(), lane = tid & 31;
    const int tr = (wv & 3) * 4 + (lane & 3);
    const int tc = (wv >> 2) * 8 + (lane >> 2);
    const int r_blk = blockIdx.x * BM, c_blk = blockIdx.y * BN;
    const int wr0 = tid >> 2, wk = tid & 3, wk4 = wk * 4;
    const int wr0_sw = wr0 ^ (wk << 2);

    const float * wp0 = (r_blk + wr0 < M)      ? (W + (size_t) (r_blk + wr0) * K)      : nullptr;
    const float * wp1 = (r_blk + wr0 + 64 < M) ? (W + (size_t) (r_blk + wr0 + 64) * K) : nullptr;
    const float * xp  = (c_blk + wr0 < N)      ? (X + (size_t) (c_blk + wr0) * ldx)    : nullptr;

    float4 acc0[4] = {}, acc1[4] = {};
    int cur = 0;
    {
        const float4 w0 = wp0 ? *(const float4 *) (wp0 + wk4) : make_float4(0, 0, 0, 0);
        const float4 w1 = wp1 ? *(const float4 *) (wp1 + wk4) : make_float4(0, 0, 0, 0);
        const float4 xv = xp  ? *(const float4 *) (xp  + wk4) : make_float4(0, 0, 0, 0);
        smW[0][wk4 + 0][wr0_sw] = w0.x; smW[0][wk4 + 1][wr0_sw] = w0.y; smW[0][wk4 + 2][wr0_sw] = w0.z; smW[0][wk4 + 3][wr0_sw] = w0.w;
        smW[0][wk4 + 0][wr0_sw + 64] = w1.x; smW[0][wk4 + 1][wr0_sw + 64] = w1.y; smW[0][wk4 + 2][wr0_sw + 64] = w1.z; smW[0][wk4 + 3][wr0_sw + 64] = w1.w;
        smX[0][wk4 + 0][wr0_sw] = xv.x; smX[0][wk4 + 1][wr0_sw] = xv.y; smX[0][wk4 + 2][wr0_sw] = xv.z; smX[0][wk4 + 3][wr0_sw] = xv.w;
    }
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int nxt = cur ^ 1;
        float4 w0_n = make_float4(0, 0, 0, 0), w1_n = make_float4(0, 0, 0, 0), x_n = make_float4(0, 0, 0, 0);
        if (k0 + BK < K) {
            if (wp0) w0_n = *(const float4 *) (wp0 + k0 + BK + wk4);
            if (wp1) w1_n = *(const float4 *) (wp1 + k0 + BK + wk4);
            if (xp)  x_n  = *(const float4 *) (xp  + k0 + BK + wk4);
        }
#pragma unroll 4
        for (int k = 0; k < BK; ++k) {
            const int sw = (k >> 2) << 2;
            const float4 wa = *(const float4 *) (&smW[cur][k][(tr * 8) ^ sw]);
            const float4 wb = *(const float4 *) (&smW[cur][k][(tr * 8 + 4) ^ sw]);
            const float4 xv = *(const float4 *) (&smX[cur][k][(tc * 4) ^ sw]);
            acc0[0].x = fmaf(wa.x, xv.x, acc0[0].x); acc0[0].y = fmaf(wa.y, xv.x, acc0[0].y); acc0[0].z = fmaf(wa.z, xv.x, acc0[0].z); acc0[0].w = fmaf(wa.w, xv.x, acc0[0].w);
            acc1[0].x = fmaf(wb.x, xv.x, acc1[0].x); acc1[0].y = fmaf(wb.y, xv.x, acc1[0].y); acc1[0].z = fmaf(wb.z, xv.x, acc1[0].z); acc1[0].w = fmaf(wb.w, xv.x, acc1[0].w);
            acc0[1].x = fmaf(wa.x, xv.y, acc0[1].x); acc0[1].y = fmaf(wa.y, xv.y, acc0[1].y); acc0[1].z = fmaf(wa.z, xv.y, acc0[1].z); acc0[1].w = fmaf(wa.w, xv.y, acc0[1].w);
            acc1[1].x = fmaf(wb.x, xv.y, acc1[1].x); acc1[1].y = fmaf(wb.y, xv.y, acc1[1].y); acc1[1].z = fmaf(wb.z, xv.y, acc1[1].z); acc1[1].w = fmaf(wb.w, xv.y, acc1[1].w);
            acc0[2].x = fmaf(wa.x, xv.z, acc0[2].x); acc0[2].y = fmaf(wa.y, xv.z, acc0[2].y); acc0[2].z = fmaf(wa.z, xv.z, acc0[2].z); acc0[2].w = fmaf(wa.w, xv.z, acc0[2].w);
            acc1[2].x = fmaf(wb.x, xv.z, acc1[2].x); acc1[2].y = fmaf(wb.y, xv.z, acc1[2].y); acc1[2].z = fmaf(wb.z, xv.z, acc1[2].z); acc1[2].w = fmaf(wb.w, xv.z, acc1[2].w);
            acc0[3].x = fmaf(wa.x, xv.w, acc0[3].x); acc0[3].y = fmaf(wa.y, xv.w, acc0[3].y); acc0[3].z = fmaf(wa.z, xv.w, acc0[3].z); acc0[3].w = fmaf(wa.w, xv.w, acc0[3].w);
            acc1[3].x = fmaf(wb.x, xv.w, acc1[3].x); acc1[3].y = fmaf(wb.y, xv.w, acc1[3].y); acc1[3].z = fmaf(wb.z, xv.w, acc1[3].z); acc1[3].w = fmaf(wb.w, xv.w, acc1[3].w);
        }
        if (k0 + BK < K) {
            smW[nxt][wk4 + 0][wr0_sw] = w0_n.x; smW[nxt][wk4 + 1][wr0_sw] = w0_n.y; smW[nxt][wk4 + 2][wr0_sw] = w0_n.z; smW[nxt][wk4 + 3][wr0_sw] = w0_n.w;
            smW[nxt][wk4 + 0][wr0_sw + 64] = w1_n.x; smW[nxt][wk4 + 1][wr0_sw + 64] = w1_n.y; smW[nxt][wk4 + 2][wr0_sw + 64] = w1_n.z; smW[nxt][wk4 + 3][wr0_sw + 64] = w1_n.w;
            smX[nxt][wk4 + 0][wr0_sw] = x_n.x; smX[nxt][wk4 + 1][wr0_sw] = x_n.y; smX[nxt][wk4 + 2][wr0_sw] = x_n.z; smX[nxt][wk4 + 3][wr0_sw] = x_n.w;
            __syncthreads();
            cur = nxt;
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gc = c_blk + tc * 4 + j;
        if (gc < N) {
            float * dst = Y + (size_t) gc * ldy + r_blk + tr * 8;
            if (r_blk + tr * 8 + 7 < M && (ldy & 3) == 0 && ((((uintptr_t) dst) & 15) == 0)) {
                *(float4 *) (dst)     = acc0[j];
                *(float4 *) (dst + 4) = acc1[j];
            } else {
                const float v[8] = {acc0[j].x, acc0[j].y, acc0[j].z, acc0[j].w, acc1[j].x, acc1[j].y, acc1[j].z, acc1[j].w};
                for (int i = 0; i < 8; ++i) {
                    if (r_blk + tr * 8 + i < M) dst[i] = v[i];
                }
            }
        }
    }
}

// Pure-FP32 exact tiled 128x128 SGEMM, BK=32: 8 lanes cover one full 128-byte cache line per row (fully coalesced,
// robust against a cold Infinity Cache), XOR-swizzled conflict-free LDS (32 KiB), 8x8 register micro-tile.
__global__ void __launch_bounds__(256, 2) k_gemm_f32_128x128(const float * __restrict__ W, int K, int M,
                                                             const float * __restrict__ X, int ldx, int N,
                                                             float * __restrict__ Y, int ldy) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ float smW[BK][BM];
    __shared__ float smX[BK][BN];

    const int tid = threadIdx.x;
    const int wv = wave_id(), lane = tid & 31;
    const int tr = (wv & 3) * 4 + (lane & 3);
    const int tc = (wv >> 2) * 8 + (lane >> 2);
    const int r_blk = blockIdx.x * BM, c_blk = blockIdx.y * BN;

    const int lr = tid >> 3, lk4 = (tid & 7) * 4;
    const int sw_l = (tid & 7) << 2;
    const int s0 = (lr + 0) ^ sw_l, s1 = (lr + 32) ^ sw_l, s2 = (lr + 64) ^ sw_l, s3 = (lr + 96) ^ sw_l;

    const float * wp[4];
    const float * xp[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wp[i] = (r_blk + lr + 32 * i < M) ? (W + (size_t) (r_blk + lr + 32 * i) * K) : nullptr;
        xp[i] = (c_blk + lr + 32 * i < N) ? (X + (size_t) (c_blk + lr + 32 * i) * ldx) : nullptr;
    }

    float4 acc0[8] = {}, acc1[8] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
        float4 w[4], x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = wp[i] ? *(const float4 *) (wp[i] + k0 + lk4) : make_float4(0, 0, 0, 0);
            x[i] = xp[i] ? *(const float4 *) (xp[i] + k0 + lk4) : make_float4(0, 0, 0, 0);
        }
        const int ss[4] = {s0, s1, s2, s3};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            smW[lk4 + 0][ss[i]] = w[i].x; smW[lk4 + 1][ss[i]] = w[i].y; smW[lk4 + 2][ss[i]] = w[i].z; smW[lk4 + 3][ss[i]] = w[i].w;
            smX[lk4 + 0][ss[i]] = x[i].x; smX[lk4 + 1][ss[i]] = x[i].y; smX[lk4 + 2][ss[i]] = x[i].z; smX[lk4 + 3][ss[i]] = x[i].w;
        }
        __syncthreads();

#pragma unroll 4
        for (int k = 0; k < BK; ++k) {
            const int sw = (k >> 2) << 2;
            const float4 wa = *(const float4 *) (&smW[k][(tr * 8 + 0) ^ sw]);
            const float4 wb = *(const float4 *) (&smW[k][(tr * 8 + 4) ^ sw]);
            const float4 xa = *(const float4 *) (&smX[k][(tc * 8 + 0) ^ sw]);
            const float4 xb = *(const float4 *) (&smX[k][(tc * 8 + 4) ^ sw]);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xj = xv[j];
                acc0[j].x = fmaf(wa.x, xj, acc0[j].x); acc0[j].y = fmaf(wa.y, xj, acc0[j].y);
                acc0[j].z = fmaf(wa.z, xj, acc0[j].z); acc0[j].w = fmaf(wa.w, xj, acc0[j].w);
                acc1[j].x = fmaf(wb.x, xj, acc1[j].x); acc1[j].y = fmaf(wb.y, xj, acc1[j].y);
                acc1[j].z = fmaf(wb.z, xj, acc1[j].z); acc1[j].w = fmaf(wb.w, xj, acc1[j].w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gc = c_blk + tc * 8 + j;
        if (gc < N) {
            float * dst = Y + (size_t) gc * ldy + r_blk + tr * 8;
            if (r_blk + tr * 8 + 7 < M && (ldy & 3) == 0 && ((((uintptr_t) dst) & 15) == 0)) {
                *(float4 *) (dst)     = acc0[j];
                *(float4 *) (dst + 4) = acc1[j];
            } else {
                const float v[8] = {acc0[j].x, acc0[j].y, acc0[j].z, acc0[j].w, acc1[j].x, acc1[j].y, acc1[j].z, acc1[j].w};
                for (int i = 0; i < 8; ++i) {
                    if (r_blk + tr * 8 + i < M) dst[i] = v[i];
                }
            }
        }
    }
}

// ---- tiled 128x64 & 128x32 v_perm_b32 + sdot4 MXFP4 grouped prefill GEMM (zero-gather + fused Q8_0 epilogue)

template <bool OUT_Q8>
__global__ void __launch_bounds__(256) k_gemm_mxfp4_128x64(const uint8_t * const * __restrict__ experts, uint64_t rb,
                                                           int n_in, int n_out, const int8_t * __restrict__ xq,
                                                           const float * __restrict__ xd,
                                                           const int32_t * __restrict__ row_idx,
                                                           const int32_t * __restrict__ tiles,
                                                           float * __restrict__ y_f32, int ldy,
                                                           int8_t * __restrict__ y_q8, float * __restrict__ y_d,
                                                           float relu_c) {
    __shared__ int32_t smW[2][8][128];
    __shared__ float   smWd[2][128];
    __shared__ int32_t smX[2][8][64];
    __shared__ float   smXd[2][64];

    const int tid = threadIdx.x;
    const int ti = blockIdx.y;
    const int e  = tiles[3 * ti + 0];
    const int c0 = tiles[3 * ti + 1];
    const int cn = tiles[3 * ti + 2];  // 1 .. 64
    const int r_blk = blockIdx.x * 128;
    const int NB = n_in >> 5;
    const nc_gptr_u8 base = (nc_gptr_u8) experts[e];

    const int w = wave_id(), lane = tid & 31;
    const int wr = w & 3, wc = w >> 2;
    const int tr = wr * 4 + (lane & 3);
    const int tc = wc * 8 + (lane >> 2);

    const int lr = tid >> 1, lhalf = tid & 1;
    const int lc = tid >> 2, lk = tid & 3;
    const int lr_sw = lr ^ (lhalf << 2);
    const int lc_sw = lc ^ (lk << 2);
    const int gr_ld = r_blk + lr;
    const nc_gptr_u8 w_row = gr_ld < n_out ? (base + (uint64_t) gr_ld * rb) : nullptr;
    const int x_src_row = (lc < cn) ? (row_idx ? row_idx[c0 + lc] : (c0 + lc)) : -1;
    const int8_t * x_row = (x_src_row >= 0) ? (xq + (size_t) x_src_row * n_in) : nullptr;
    const float * xd_row = (x_src_row >= 0) ? (xd + (size_t) x_src_row * NB) : nullptr;

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    {
        if (w_row) {
            const nc_u32x2 qq = nc_ld_u2(w_row + 1 + 8 * lhalf);
            smW[0][2 * lhalf + 0][lr_sw] = mxfp4_unpack4_i8(qq.x, 0);
            smW[0][2 * lhalf + 1][lr_sw] = mxfp4_unpack4_i8(qq.y, 0);
            smW[0][2 * lhalf + 4][lr_sw] = mxfp4_unpack4_i8(qq.x, 4);
            smW[0][2 * lhalf + 5][lr_sw] = mxfp4_unpack4_i8(qq.y, 4);
            if (lhalf == 0) smWd[0][lr] = q4d_e8m0_half(w_row[0]);
        } else {
            smW[0][2 * lhalf + 0][lr_sw] = 0; smW[0][2 * lhalf + 1][lr_sw] = 0;
            smW[0][2 * lhalf + 4][lr_sw] = 0; smW[0][2 * lhalf + 5][lr_sw] = 0;
            if (lhalf == 0) smWd[0][lr] = 0.0f;
        }
        if (x_row) {
            const int2 xv = *(const int2 *) (x_row + 8 * lk);
            smX[0][2 * lk + 0][lc_sw] = xv.x; smX[0][2 * lk + 1][lc_sw] = xv.y;
            if (lk == 0) smXd[0][lc] = xd_row[0];
        } else {
            smX[0][2 * lk + 0][lc_sw] = 0; smX[0][2 * lk + 1][lc_sw] = 0;
            if (lk == 0) smXd[0][lc] = 0.0f;
        }
    }
    __syncthreads();

    int cur = 0;
    for (int blk = 0; blk < NB; ++blk) {
        const int nxt = cur ^ 1;
        nc_u32x2 qq_n = {0, 0};
        uint8_t sc_n = 0;
        int2 xv_n = {0, 0};
        float xd_n = 0.0f;
        if (blk + 1 < NB) {
            if (w_row) {
                const nc_gptr_u8 bp = w_row + __umul24((uint32_t) (blk + 1), 17u);
                qq_n = nc_ld_u2(bp + 1 + 8 * lhalf);
                if (lhalf == 0) sc_n = bp[0];
            }
            if (x_row) {
                xv_n = *(const int2 *) (x_row + (blk + 1) * 32 + 8 * lk);
                if (lk == 0) xd_n = xd_row[blk + 1];
            }
        }

        int s[8][4] = {};
#pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            const int wsw = ((k >> 1) & 1) << 2;
            const int xsw = (k >> 1) << 2;
            const int4 wa = *(const int4 *) (&smW[cur][k][(tr * 8) ^ wsw]);
            const int4 wb = *(const int4 *) (&smW[cur][k][(tr * 8 + 4) ^ wsw]);
            const int4 xv = *(const int4 *) (&smX[cur][k][(tc * 4) ^ xsw]);
            s[0][0] = dot4_ss(wa.x, xv.x, s[0][0]); s[0][1] = dot4_ss(wa.x, xv.y, s[0][1]); s[0][2] = dot4_ss(wa.x, xv.z, s[0][2]); s[0][3] = dot4_ss(wa.x, xv.w, s[0][3]);
            s[1][0] = dot4_ss(wa.y, xv.x, s[1][0]); s[1][1] = dot4_ss(wa.y, xv.y, s[1][1]); s[1][2] = dot4_ss(wa.y, xv.z, s[1][2]); s[1][3] = dot4_ss(wa.y, xv.w, s[1][3]);
            s[2][0] = dot4_ss(wa.z, xv.x, s[2][0]); s[2][1] = dot4_ss(wa.z, xv.y, s[2][1]); s[2][2] = dot4_ss(wa.z, xv.z, s[2][2]); s[2][3] = dot4_ss(wa.z, xv.w, s[2][3]);
            s[3][0] = dot4_ss(wa.w, xv.x, s[3][0]); s[3][1] = dot4_ss(wa.w, xv.y, s[3][1]); s[3][2] = dot4_ss(wa.w, xv.z, s[3][2]); s[3][3] = dot4_ss(wa.w, xv.w, s[3][3]);
            s[4][0] = dot4_ss(wb.x, xv.x, s[4][0]); s[4][1] = dot4_ss(wb.x, xv.y, s[4][1]); s[4][2] = dot4_ss(wb.x, xv.z, s[4][2]); s[4][3] = dot4_ss(wb.x, xv.w, s[4][3]);
            s[5][0] = dot4_ss(wb.y, xv.x, s[5][0]); s[5][1] = dot4_ss(wb.y, xv.y, s[5][1]); s[5][2] = dot4_ss(wb.y, xv.z, s[5][2]); s[5][3] = dot4_ss(wb.y, xv.w, s[5][3]);
            s[6][0] = dot4_ss(wb.z, xv.x, s[6][0]); s[6][1] = dot4_ss(wb.z, xv.y, s[6][1]); s[6][2] = dot4_ss(wb.z, xv.z, s[6][2]); s[6][3] = dot4_ss(wb.z, xv.w, s[6][3]);
            s[7][0] = dot4_ss(wb.w, xv.x, s[7][0]); s[7][1] = dot4_ss(wb.w, xv.y, s[7][1]); s[7][2] = dot4_ss(wb.w, xv.z, s[7][2]); s[7][3] = dot4_ss(wb.w, xv.w, s[7][3]);
        }
        const float4 wda = *(const float4 *) (&smWd[cur][tr * 8]);
        const float4 wdb = *(const float4 *) (&smWd[cur][tr * 8 + 4]);
        const float4 xda = *(const float4 *) (&smXd[cur][tc * 4]);
        const float wd[8] = {wda.x, wda.y, wda.z, wda.w, wdb.x, wdb.y, wdb.z, wdb.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wi = wd[i];
            acc[i][0] = fmaf(wi * xda.x, (float) s[i][0], acc[i][0]);
            acc[i][1] = fmaf(wi * xda.y, (float) s[i][1], acc[i][1]);
            acc[i][2] = fmaf(wi * xda.z, (float) s[i][2], acc[i][2]);
            acc[i][3] = fmaf(wi * xda.w, (float) s[i][3], acc[i][3]);
        }

        if (blk + 1 < NB) {
            if (w_row) {
                smW[nxt][2 * lhalf + 0][lr_sw] = mxfp4_unpack4_i8(qq_n.x, 0);
                smW[nxt][2 * lhalf + 1][lr_sw] = mxfp4_unpack4_i8(qq_n.y, 0);
                smW[nxt][2 * lhalf + 4][lr_sw] = mxfp4_unpack4_i8(qq_n.x, 4);
                smW[nxt][2 * lhalf + 5][lr_sw] = mxfp4_unpack4_i8(qq_n.y, 4);
                if (lhalf == 0) smWd[nxt][lr] = q4d_e8m0_half(sc_n);
            } else {
                smW[nxt][2 * lhalf + 0][lr_sw] = 0; smW[nxt][2 * lhalf + 1][lr_sw] = 0;
                smW[nxt][2 * lhalf + 4][lr_sw] = 0; smW[nxt][2 * lhalf + 5][lr_sw] = 0;
                if (lhalf == 0) smWd[nxt][lr] = 0.0f;
            }
            if (x_row) {
                smX[nxt][2 * lk + 0][lc_sw] = xv_n.x; smX[nxt][2 * lk + 1][lc_sw] = xv_n.y;
                if (lk == 0) smXd[nxt][lc] = xd_n;
            } else {
                smX[nxt][2 * lk + 0][lc_sw] = 0; smX[nxt][2 * lk + 1][lc_sw] = 0;
                if (lk == 0) smXd[nxt][lc] = 0.0f;
            }
            __syncthreads();
            cur = nxt;
        }
    }

    if constexpr (OUT_Q8) {
        const int NB_out = n_out >> 5;
        const int blk_out = (r_blk >> 5) + wr;
        const int lane_in4 = lane & 3;
        if (blk_out < NB_out) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = tc * 4 + j;
                if (col < cn) {
                    float v[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v[i] = q8_act(acc[i][j], relu_c);
                    }
                    float a = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                    a = fmaxf(a, __shfl_xor(a, 1, 32));
                    a = fmaxf(a, __shfl_xor(a, 2, 32));
                    const float d = a / 127.0f;
                    const float inv = d > 0.0f ? (127.0f / a) : 0.0f;
                    uint32_t p0 = ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[0] * inv))
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[1] * inv) << 8)
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[2] * inv) << 16)
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[3] * inv) << 24);
                    uint32_t p1 = ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[4] * inv))
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[5] * inv) << 8)
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[6] * inv) << 16)
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[7] * inv) << 24);
                    *(uint2 *) (y_q8 + (size_t) (c0 + col) * n_out + r_blk + tr * 8) = make_uint2(p0, p1);
                    if (lane_in4 == 0) {
                        y_d[(size_t) (c0 + col) * NB_out + blk_out] = d;
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = tc * 4 + j;
            if (col < cn) {
                float * dst = y_f32 + (size_t) (c0 + col) * ldy + r_blk + tr * 8;
                if (relu_c == 0.0f && r_blk + tr * 8 + 7 < n_out && (ldy & 3) == 0 && ((((uintptr_t) dst) & 15) == 0)) {
                    *(float4 *) (dst)     = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                    *(float4 *) (dst + 4) = make_float4(acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (r_blk + tr * 8 + i < n_out) {
                            dst[i] = q8_act(acc[i][j], relu_c);
                        }
                    }
                }
            }
        }
    }
}

template <bool OUT_Q8>
__global__ void __launch_bounds__(128) k_gemm_mxfp4_128x32(const uint8_t * const * __restrict__ experts, uint64_t rb,
                                                           int n_in, int n_out, const int8_t * __restrict__ xq,
                                                           const float * __restrict__ xd,
                                                           const int32_t * __restrict__ row_idx,
                                                           const int32_t * __restrict__ tiles,
                                                           float * __restrict__ y_f32, int ldy,
                                                           int8_t * __restrict__ y_q8, float * __restrict__ y_d,
                                                           float relu_c) {
    __shared__ int32_t smW[2][8][128];
    __shared__ float   smWd[2][128];
    __shared__ int32_t smX[2][8][32];
    __shared__ float   smXd[2][32];

    const int tid = threadIdx.x;
    const int ti = blockIdx.y;
    const int e  = tiles[3 * ti + 0];
    const int c0 = tiles[3 * ti + 1];
    const int cn = tiles[3 * ti + 2];  // 1 .. 32
    const int r_blk = blockIdx.x * 128;
    const int NB = n_in >> 5;
    const nc_gptr_u8 base = (nc_gptr_u8) experts[e];

    const int w = wave_id(), lane = tid & 31;
    const int tr = w * 4 + (lane & 3);
    const int tc = lane >> 2;  // 0..7 -> 32 cols

    const int lr = tid;        // 128 threads = 128 rows
    const int lc = tid >> 2, lk = tid & 3;
    const int lc_sw = lc ^ (lk << 2);
    const int gr_ld = r_blk + lr;
    const nc_gptr_u8 w_row = gr_ld < n_out ? (base + (uint64_t) gr_ld * rb) : nullptr;
    const int x_src_row = (lc < cn) ? (row_idx ? row_idx[c0 + lc] : (c0 + lc)) : -1;
    const int8_t * x_row = (x_src_row >= 0) ? (xq + (size_t) x_src_row * n_in) : nullptr;
    const float * xd_row = (x_src_row >= 0) ? (xd + (size_t) x_src_row * NB) : nullptr;

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    {
        if (w_row) {
            const nc_u32x4 qq = nc_ld_u4(w_row + 1);
            smW[0][0][lr] = mxfp4_unpack4_i8(qq.x, 0); smW[0][1][lr] = mxfp4_unpack4_i8(qq.y, 0);
            smW[0][2][lr] = mxfp4_unpack4_i8(qq.z, 0); smW[0][3][lr] = mxfp4_unpack4_i8(qq.w, 0);
            smW[0][4][lr] = mxfp4_unpack4_i8(qq.x, 4); smW[0][5][lr] = mxfp4_unpack4_i8(qq.y, 4);
            smW[0][6][lr] = mxfp4_unpack4_i8(qq.z, 4); smW[0][7][lr] = mxfp4_unpack4_i8(qq.w, 4);
            smWd[0][lr] = q4d_e8m0_half(w_row[0]);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) smW[0][k][lr] = 0;
            smWd[0][lr] = 0.0f;
        }
        if (x_row) {
            const int2 xv = *(const int2 *) (x_row + 8 * lk);
            smX[0][2 * lk + 0][lc_sw] = xv.x; smX[0][2 * lk + 1][lc_sw] = xv.y;
            if (lk == 0) smXd[0][lc] = xd_row[0];
        } else {
            smX[0][2 * lk + 0][lc_sw] = 0; smX[0][2 * lk + 1][lc_sw] = 0;
            if (lk == 0) smXd[0][lc] = 0.0f;
        }
    }
    __syncthreads();

    int cur = 0;
    for (int blk = 0; blk < NB; ++blk) {
        const int nxt = cur ^ 1;
        nc_u32x4 qq_n = {0, 0, 0, 0};
        uint8_t sc_n = 0;
        int2 xv_n = {0, 0};
        float xd_n = 0.0f;
        if (blk + 1 < NB) {
            if (w_row) {
                const nc_gptr_u8 bp = w_row + __umul24((uint32_t) (blk + 1), 17u);
                qq_n = nc_ld_u4(bp + 1);
                sc_n = bp[0];
            }
            if (x_row) {
                xv_n = *(const int2 *) (x_row + (blk + 1) * 32 + 8 * lk);
                if (lk == 0) xd_n = xd_row[blk + 1];
            }
        }

        int s[8][4] = {};
#pragma unroll 2
        for (int k = 0; k < 8; ++k) {
            const int xsw = (k >> 1) << 2;
            const int4 wa = *(const int4 *) (&smW[cur][k][tr * 8]);
            const int4 wb = *(const int4 *) (&smW[cur][k][tr * 8 + 4]);
            const int4 xv = *(const int4 *) (&smX[cur][k][(tc * 4) ^ xsw]);
            s[0][0] = dot4_ss(wa.x, xv.x, s[0][0]); s[0][1] = dot4_ss(wa.x, xv.y, s[0][1]); s[0][2] = dot4_ss(wa.x, xv.z, s[0][2]); s[0][3] = dot4_ss(wa.x, xv.w, s[0][3]);
            s[1][0] = dot4_ss(wa.y, xv.x, s[1][0]); s[1][1] = dot4_ss(wa.y, xv.y, s[1][1]); s[1][2] = dot4_ss(wa.y, xv.z, s[1][2]); s[1][3] = dot4_ss(wa.y, xv.w, s[1][3]);
            s[2][0] = dot4_ss(wa.z, xv.x, s[2][0]); s[2][1] = dot4_ss(wa.z, xv.y, s[2][1]); s[2][2] = dot4_ss(wa.z, xv.z, s[2][2]); s[2][3] = dot4_ss(wa.z, xv.w, s[2][3]);
            s[3][0] = dot4_ss(wa.w, xv.x, s[3][0]); s[3][1] = dot4_ss(wa.w, xv.y, s[3][1]); s[3][2] = dot4_ss(wa.w, xv.z, s[3][2]); s[3][3] = dot4_ss(wa.w, xv.w, s[3][3]);
            s[4][0] = dot4_ss(wb.x, xv.x, s[4][0]); s[4][1] = dot4_ss(wb.x, xv.y, s[4][1]); s[4][2] = dot4_ss(wb.x, xv.z, s[4][2]); s[4][3] = dot4_ss(wb.x, xv.w, s[4][3]);
            s[5][0] = dot4_ss(wb.y, xv.x, s[5][0]); s[5][1] = dot4_ss(wb.y, xv.y, s[5][1]); s[5][2] = dot4_ss(wb.y, xv.z, s[5][2]); s[5][3] = dot4_ss(wb.y, xv.w, s[5][3]);
            s[6][0] = dot4_ss(wb.z, xv.x, s[6][0]); s[6][1] = dot4_ss(wb.z, xv.y, s[6][1]); s[6][2] = dot4_ss(wb.z, xv.z, s[6][2]); s[6][3] = dot4_ss(wb.z, xv.w, s[6][3]);
            s[7][0] = dot4_ss(wb.w, xv.x, s[7][0]); s[7][1] = dot4_ss(wb.w, xv.y, s[7][1]); s[7][2] = dot4_ss(wb.w, xv.z, s[7][2]); s[7][3] = dot4_ss(wb.w, xv.w, s[7][3]);
        }
        const float4 wda = *(const float4 *) (&smWd[cur][tr * 8]);
        const float4 wdb = *(const float4 *) (&smWd[cur][tr * 8 + 4]);
        const float4 xda = *(const float4 *) (&smXd[cur][tc * 4]);
        const float wd[8] = {wda.x, wda.y, wda.z, wda.w, wdb.x, wdb.y, wdb.z, wdb.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wi = wd[i];
            acc[i][0] = fmaf(wi * xda.x, (float) s[i][0], acc[i][0]);
            acc[i][1] = fmaf(wi * xda.y, (float) s[i][1], acc[i][1]);
            acc[i][2] = fmaf(wi * xda.z, (float) s[i][2], acc[i][2]);
            acc[i][3] = fmaf(wi * xda.w, (float) s[i][3], acc[i][3]);
        }

        if (blk + 1 < NB) {
            if (w_row) {
                smW[nxt][0][lr] = mxfp4_unpack4_i8(qq_n.x, 0); smW[nxt][1][lr] = mxfp4_unpack4_i8(qq_n.y, 0);
                smW[nxt][2][lr] = mxfp4_unpack4_i8(qq_n.z, 0); smW[nxt][3][lr] = mxfp4_unpack4_i8(qq_n.w, 0);
                smW[nxt][4][lr] = mxfp4_unpack4_i8(qq_n.x, 4); smW[nxt][5][lr] = mxfp4_unpack4_i8(qq_n.y, 4);
                smW[nxt][6][lr] = mxfp4_unpack4_i8(qq_n.z, 4); smW[nxt][7][lr] = mxfp4_unpack4_i8(qq_n.w, 4);
                smWd[nxt][lr] = q4d_e8m0_half(sc_n);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) smW[nxt][k][lr] = 0;
                smWd[nxt][lr] = 0.0f;
            }
            if (x_row) {
                smX[nxt][2 * lk + 0][lc_sw] = xv_n.x; smX[nxt][2 * lk + 1][lc_sw] = xv_n.y;
                if (lk == 0) smXd[nxt][lc] = xd_n;
            } else {
                smX[nxt][2 * lk + 0][lc_sw] = 0; smX[nxt][2 * lk + 1][lc_sw] = 0;
                if (lk == 0) smXd[nxt][lc] = 0.0f;
            }
            __syncthreads();
            cur = nxt;
        }
    }

    if constexpr (OUT_Q8) {
        const int NB_out = n_out >> 5;
        const int blk_out = (r_blk >> 5) + w;
        const int lane_in4 = lane & 3;
        if (blk_out < NB_out) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = tc * 4 + j;
                if (col < cn) {
                    float v[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v[i] = q8_act(acc[i][j], relu_c);
                    }
                    float a = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                    a = fmaxf(a, __shfl_xor(a, 1, 32));
                    a = fmaxf(a, __shfl_xor(a, 2, 32));
                    const float d = a / 127.0f;
                    const float inv = d > 0.0f ? (127.0f / a) : 0.0f;
                    uint32_t p0 = ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[0] * inv))
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[1] * inv) << 8)
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[2] * inv) << 16)
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[3] * inv) << 24);
                    uint32_t p1 = ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[4] * inv))
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[5] * inv) << 8)
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[6] * inv) << 16)
                                | ((uint32_t) (uint8_t) (int8_t) (int) rintf(v[7] * inv) << 24);
                    *(uint2 *) (y_q8 + (size_t) (c0 + col) * n_out + r_blk + tr * 8) = make_uint2(p0, p1);
                    if (lane_in4 == 0) {
                        y_d[(size_t) (c0 + col) * NB_out + blk_out] = d;
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = tc * 4 + j;
            if (col < cn) {
                float * dst = y_f32 + (size_t) (c0 + col) * ldy + r_blk + tr * 8;
                if (relu_c == 0.0f && r_blk + tr * 8 + 7 < n_out && (ldy & 3) == 0 && ((((uintptr_t) dst) & 15) == 0)) {
                    *(float4 *) (dst)     = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                    *(float4 *) (dst + 4) = make_float4(acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (r_blk + tr * 8 + i < n_out) {
                            dst[i] = q8_act(acc[i][j], relu_c);
                        }
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_copy_ace_v4(uint4 * __restrict__ dst, const uint4 * __restrict__ src, uint64_t n16) {
    const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        dst[i] = src[i];
    }
}
__global__ void __launch_bounds__(256) k_copy_ace_u32(uint32_t * __restrict__ dst, const uint32_t * __restrict__ src, uint64_t n4) {
    const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        dst[i] = src[i];
    }
}

// ---- tiled 64x32 v_perm_b32 + sdot4 MXFP4 grouped prefill GEMM (optional fused relu_clamp^2 epilogue)

__global__ void __launch_bounds__(128) k_gemm_mxfp4_grouped(const uint8_t * const * experts, uint64_t rb, int n_in,
                                                            int n_out, const int8_t * xq, const float * xd,
                                                            const int32_t * tiles, float * y, int ldy, float relu_c) {
    __shared__ int32_t smW[64][9];
    __shared__ float   smWd[64];
    __shared__ int32_t smX[32][9];
    __shared__ float   smXd[32];

    const int tid = threadIdx.x;
    const int ti = blockIdx.y;
    const int e  = tiles[3 * ti + 0];
    const int c0 = tiles[3 * ti + 1];
    const int cn = tiles[3 * ti + 2];  // 1 .. 32
    const int r_blk = blockIdx.x * 64;
    const int NB = n_in >> 5;
    const nc_gptr_u8 base = (nc_gptr_u8) experts[e];

    const int lr = tid >> 1, lhalf = tid & 1;  // 2 threads per weight row (64 rows)
    const int lc = tid >> 2, lk = tid & 3;     // 4 threads per input column (32 cols)
    const int tr = tid >> 3, tc = tid & 7;     // 16 x 8 compute grid (4x4 micro-tile)

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int gr_ld = r_blk + lr;
    const nc_gptr_u8 w_row = gr_ld < n_out ? (base + (uint64_t) gr_ld * rb) : nullptr;
    const int8_t *  x_row = lc < cn ? (xq + (size_t) (c0 + lc) * n_in) : nullptr;
    const float *   xd_row = lc < cn ? (xd + (size_t) (c0 + lc) * NB) : nullptr;

    for (int blk = 0; blk < NB; ++blk) {
        if (w_row) {
            const nc_gptr_u8 bp = w_row + __umul24((uint32_t) blk, 17u);
            const nc_u32x2 qq = *(nc_gptr_u2) (bp + 1 + 8 * lhalf);
            smW[lr][2 * lhalf + 0] = mxfp4_unpack4_i8(qq.x, 0);
            smW[lr][2 * lhalf + 1] = mxfp4_unpack4_i8(qq.y, 0);
            smW[lr][2 * lhalf + 4] = mxfp4_unpack4_i8(qq.x, 4);
            smW[lr][2 * lhalf + 5] = mxfp4_unpack4_i8(qq.y, 4);
            if (lhalf == 0) {
                smWd[lr] = q4d_e8m0_half(bp[0]);
            }
        } else {
            smW[lr][2 * lhalf + 0] = 0;
            smW[lr][2 * lhalf + 1] = 0;
            smW[lr][2 * lhalf + 4] = 0;
            smW[lr][2 * lhalf + 5] = 0;
            if (lhalf == 0) smWd[lr] = 0.0f;
        }
        if (x_row) {
            const int2 xv = *(const int2 *) (x_row + blk * 32 + 8 * lk);
            smX[lc][2 * lk] = xv.x;
            smX[lc][2 * lk + 1] = xv.y;
            if (lk == 0) smXd[lc] = xd_row[blk];
        } else {
            smX[lc][2 * lk] = 0;
            smX[lc][2 * lk + 1] = 0;
            if (lk == 0) smXd[lc] = 0.0f;
        }
        __syncthreads();

        int s[4][4] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int w0 = smW[tr * 4 + 0][k], w1 = smW[tr * 4 + 1][k], w2 = smW[tr * 4 + 2][k], w3 = smW[tr * 4 + 3][k];
            const int x0 = smX[tc * 4 + 0][k], x1 = smX[tc * 4 + 1][k], x2 = smX[tc * 4 + 2][k], x3 = smX[tc * 4 + 3][k];
            s[0][0] = dot4_ss(w0, x0, s[0][0]); s[0][1] = dot4_ss(w0, x1, s[0][1]); s[0][2] = dot4_ss(w0, x2, s[0][2]); s[0][3] = dot4_ss(w0, x3, s[0][3]);
            s[1][0] = dot4_ss(w1, x0, s[1][0]); s[1][1] = dot4_ss(w1, x1, s[1][1]); s[1][2] = dot4_ss(w1, x2, s[1][2]); s[1][3] = dot4_ss(w1, x3, s[1][3]);
            s[2][0] = dot4_ss(w2, x0, s[2][0]); s[2][1] = dot4_ss(w2, x1, s[2][1]); s[2][2] = dot4_ss(w2, x2, s[2][2]); s[2][3] = dot4_ss(w2, x3, s[2][3]);
            s[3][0] = dot4_ss(w3, x0, s[3][0]); s[3][1] = dot4_ss(w3, x1, s[3][1]); s[3][2] = dot4_ss(w3, x2, s[3][2]); s[3][3] = dot4_ss(w3, x3, s[3][3]);
        }
        const float wd0 = smWd[tr * 4 + 0], wd1 = smWd[tr * 4 + 1], wd2 = smWd[tr * 4 + 2], wd3 = smWd[tr * 4 + 3];
        const float xd0 = smXd[tc * 4 + 0], xd1 = smXd[tc * 4 + 1], xd2 = smXd[tc * 4 + 2], xd3 = smXd[tc * 4 + 3];
        acc[0][0] = fmaf(wd0 * xd0, (float) s[0][0], acc[0][0]); acc[0][1] = fmaf(wd0 * xd1, (float) s[0][1], acc[0][1]);
        acc[0][2] = fmaf(wd0 * xd2, (float) s[0][2], acc[0][2]); acc[0][3] = fmaf(wd0 * xd3, (float) s[0][3], acc[0][3]);
        acc[1][0] = fmaf(wd1 * xd0, (float) s[1][0], acc[1][0]); acc[1][1] = fmaf(wd1 * xd1, (float) s[1][1], acc[1][1]);
        acc[1][2] = fmaf(wd1 * xd2, (float) s[1][2], acc[1][2]); acc[1][3] = fmaf(wd1 * xd3, (float) s[1][3], acc[1][3]);
        acc[2][0] = fmaf(wd2 * xd0, (float) s[2][0], acc[2][0]); acc[2][1] = fmaf(wd2 * xd1, (float) s[2][1], acc[2][1]);
        acc[2][2] = fmaf(wd2 * xd2, (float) s[2][2], acc[2][2]); acc[2][3] = fmaf(wd2 * xd3, (float) s[2][3], acc[2][3]);
        acc[3][0] = fmaf(wd3 * xd0, (float) s[3][0], acc[3][0]); acc[3][1] = fmaf(wd3 * xd1, (float) s[3][1], acc[3][1]);
        acc[3][2] = fmaf(wd3 * xd2, (float) s[3][2], acc[3][2]); acc[3][3] = fmaf(wd3 * xd3, (float) s[3][3], acc[3][3]);
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = tc * 4 + j;
        if (col < cn) {
            float * dst = y + (size_t) (c0 + col) * ldy + r_blk + tr * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (r_blk + tr * 4 + i < n_out) {
                    float v = acc[i][j];
                    if (relu_c > 0.0f) {
                        const float th = relu_c * tanhf(v / relu_c);
                        const float rl = fmaxf(th, 0.0f);
                        v = rl * rl;
                    } else if (relu_c < 0.0f) {
                        const float rl = fmaxf(v, 0.0f);
                        v = rl * rl;
                    }
                    dst[i] = v;
                }
            }
        }
    }
}

// ---- fast MXFP4 MoE decode kernels (zero LDS staging, all NU active experts in parallel)

__device__ __forceinline__ float mxfp4_dot32_vec(const uint8_t * b, float4 a0, float4 a1, float4 a2, float4 a3,
                                                 float4 b0, float4 b1, float4 b2, float4 b3) {
    const float d = q4d_e8m0_half(b[0]);
    uint32_t qw[4];
    std::memcpy(qw, b + 1, 16);
    const float lo[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                          a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
    const float hi[16] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w,
                          b2.x, b2.y, b2.z, b2.w, b3.x, b3.y, b3.z, b3.w};
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = qw[w];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t bt = (v >> (8 * j)) & 0xFFu;
            s += (float) kvalues_mxfp4[bt & 15u] * lo[4 * w + j] + (float) kvalues_mxfp4[bt >> 4] * hi[4 * w + j];
        }
    }
    return d * s;
}

template <int ROWS>
__global__ void __launch_bounds__(512) k_up_mxfp4(const uint8_t * const * tab, int n_in, int n_out, const float * x,
                                                  int ldx, const int32_t * sel, int NU, float c, float * u) {
    const int t = blockIdx.y, k = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
    const int slot = t * NU + k;
    const int r0 = blockIdx.x * ROWS;
    const int NB = n_in >> 5;
    const uint64_t rb = (uint64_t) NB * 17;
    const uint8_t * base = tab[sel[slot]] + (uint64_t) r0 * rb;
    const float * xx = x + (size_t) t * ldx;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    // Distribute (row, block) pairs evenly across all 32 lanes so short n_in (e.g. 768 -> 24 blocks) keeps 100% of lanes busy.
    for (int it = lane; it < ROWS * NB; it += warpSize) {
        const int r = it / NB, blk = it - r * NB;
        if (r0 + r >= n_out) break;
        const float4 * x4 = (const float4 *) (xx + blk * 32);
        const float d = mxfp4_dot32_vec(base + (uint64_t) r * rb + (uint64_t) blk * 17,
                                        x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7]);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[q] += q == r ? d : 0.0f;
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) {
            const float th = c > 0.0f ? c * tanhf(o / c) : o;
            const float rl = fmaxf(th, 0.0f);
            u[(size_t) slot * n_out + r0 + q] = rl * rl;
        }
    }
}

template <int ROWS>
__global__ void __launch_bounds__(512) k_down_mxfp4(const uint8_t * const * tab, int n_in, int n_out, const float * u,
                                                    const int32_t * sel, const float * wts, int NU, float * y) {
    __shared__ float part[16][ROWS];
    const int t = blockIdx.y, k = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
    const int r0 = blockIdx.x * ROWS;
    const int NB = n_in >> 5;
    const uint64_t rb = (uint64_t) NB * 17;
    const uint8_t * base = tab[sel[t * NU + k]];
    const float * uu = u + (size_t) (t * NU + k) * n_in;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int blk = lane; blk < NB; blk += warpSize) {
        const float4 * x4 = (const float4 *) (uu + blk * 32);
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
        const float4 b0 = x4[4], b1 = x4[5], b2 = x4[6], b3 = x4[7];
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            if (r0 + q < n_out) {
                acc[q] += mxfp4_dot32_vec(base + (uint64_t) (r0 + q) * rb + (uint64_t) blk * 17, a0, a1, a2, a3, b0, b1, b2, b3);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0) part[k][q] = wts[t * NU + k] * o;
    }
    __syncthreads();
    if (threadIdx.x < ROWS && r0 + (int) threadIdx.x < n_out) {
        float s = 0.0f;
        for (int j = 0; j < NU; ++j) s += part[j][threadIdx.x];
        y[(size_t) t * n_out + r0 + threadIdx.x] = s;
    }
}

// 64 values of a Q3_K block (h = 0/1, the 16 positions l0 .. l0 + 15, every k): dot with x (the block's 256 values)
__device__ __forceinline__ float q3k_item(const uint8_t * b, int item, const float * xb) {
    const int h = item >> 1, l0 = (item & 1) * 16;
    const uint4 q = *(const u4a2 *) (b + 32 + 32 * h + l0);
    const uint4 m = *(const u4a2 *) (b + l0);
    const uint8_t * s = b + 96;
    const float d = h2f(*(const uint16_t *) (b + 108));
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, mw[4] = {m.x, m.y, m.z, m.w};
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int si = 8 * h + 2 * k + (l0 >> 4);
        const int lo = si < 8 ? (s[si] & 15) : (s[si - 8] >> 4);
        const int up = (s[8 + (si & 3)] >> (2 * (si >> 2))) & 3;
        const float dl = d * (float) ((lo | (up << 4)) - 32);
        const float4 * x4 = (const float4 *) (xb + 128 * h + 32 * k + l0);
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 xv = x4[w];
            const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q2 = (qw[w] >> (8 * j + 2 * k)) & 3;
                const int hi = (mw[w] >> (8 * j + 4 * h + k)) & 1;
                a += (float) (q2 - (hi ? 0 : 4)) * xs[j];
            }
        }
        tot += dl * a;
    }
    return tot;
}

// y = W x, Q3_K rows, x staged in group memory; 8 waves, ROWS rows a wave, (row, item) pairs dealt over the lanes
template <int ROWS>
__global__ void __launch_bounds__(256) k_gemv_q3k(const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x,
                                                  float * y) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    const int r0 = (blockIdx.x * (blockDim.x / warpSize) + wv) * ROWS;
    if (r0 >= n_out) return;
    const int NI = (n_in / 256) * 4;  // items a row
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int it = lane; it < ROWS * NI; it += warpSize) {
        const int r = it / NI, ii = it - r * NI;
        if (r0 + r >= n_out) break;
        const int blk = ii >> 2;
        const float d = q3k_item(w + (uint64_t) (r0 + r) * rb + (uint64_t) blk * 110, ii & 3, xs + 256 * blk);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[q] += q == r ? d : 0.0f;
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) y[r0 + q] = o;
    }
}

// ---- the int8 dot products at one input: x quantized to int8 in blocks of 32 (as llama.cpp's q8_1, its CPU path's
// q8_K) by each work-group into group memory, four weights a v_dot4_i32_iu8 (or sdot4 on RDNA2 gfx1030, where all
// callers pass w bytes in [0, 15] so signed and unsigned bytes are identical)
__device__ __forceinline__ int dot4(int x, int w, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, x, false, w, c, false);
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
      defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx906__) || defined(__gfx908__) || \
      defined(__gfx90a__) || defined(__gfx942__)
    return __builtin_amdgcn_sdot4(x, w, c, false);
#else
    int sum = c;
    sum += (int) (int8_t) (x & 0xff) * (int) (uint8_t) (w & 0xff);
    sum += (int) (int8_t) ((x >> 8) & 0xff) * (int) (uint8_t) ((w >> 8) & 0xff);
    sum += (int) (int8_t) ((x >> 16) & 0xff) * (int) (uint8_t) ((w >> 16) & 0xff);
    sum += (int) (int8_t) ((x >> 24) & 0xff) * (int) (uint8_t) ((w >> 24) & 0xff);
    return sum;
#endif
}

// Q3_K, 64 values: (h, l0) - qs bytes 32h + l0 .. +15, hmask bytes l0 .. +15, the 4 k's
__device__ __forceinline__ float q3k_item_i8(const uint8_t * b, int item, const int8_t * xq, const float * xd, const int * xs) {
    const int h = item >> 1, l0 = (item & 1) * 16;
    const uint4 q = *(const u4a2 *) (b + 32 + 32 * h + l0);
    const uint4 m = *(const u4a2 *) (b + l0);
    const uint8_t * s = b + 96;
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, mw[4] = {m.x, m.y, m.z, m.w};
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int si = 8 * h + 2 * k + (l0 >> 4);
        const int lo = si < 8 ? (s[si] & 15) : (s[si - 8] >> 4);
        const int up = (s[8 + (si & 3)] >> (2 * (si >> 2))) & 3;
        const int v0 = 128 * h + 32 * k + l0;
        const int4 xv = *(const int4 *) (xq + v0);
        const int xw[4] = {xv.x, xv.y, xv.z, xv.w};
        int acc = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int wq = (int) (((qw[w] >> (2 * k)) & 0x03030303u) | (((mw[w] >> (4 * h + k)) & 0x01010101u) << 2));
            acc = dot4(xw[w], wq, acc);
        }
        acc -= 4 * xs[v0 >> 4];
        tot += (float) ((lo | (up << 4)) - 32) * xd[v0 >> 5] * (float) acc;
    }
    return h2f(*(const uint16_t *) (b + 108)) * tot;
}

__device__ __forceinline__ void q4k_sm(const uint8_t * s, int j, int & sc, int & m) {
    if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}
// Q4_K, 32 values: chunk j (64 values), l0 - qs bytes 32j + l0 .. +15: their low nibbles (values 64j + l0 ..) and high
// (64j + 32 + l0 ..)
__device__ __forceinline__ float q4k_item_i8(const uint8_t * b, int item, const int8_t * xq, const float * xd, const int * xs) {
    const int j = item >> 1, l0 = (item & 1) * 16;
    const uint4 q = *(const uint4 *) (b + 16 + 32 * j + l0);
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
    const int vl = 64 * j + l0, vh = vl + 32;
    const int4 xa = *(const int4 *) (xq + vl), xb = *(const int4 *) (xq + vh);
    const int xl[4] = {xa.x, xa.y, xa.z, xa.w}, xh[4] = {xb.x, xb.y, xb.z, xb.w};
    int al = 0, ah = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        al = dot4(xl[w], (int) (qw[w] & 0x0f0f0f0fu), al);
        ah = dot4(xh[w], (int) ((qw[w] >> 4) & 0x0f0f0f0fu), ah);
    }
    // the 12 scale bytes as 3 words (b + 4 is 4-aligned): q4k_sm's bytes
    const uint32_t * s32 = (const uint32_t *) (b + 4);
    const uint32_t w0 = s32[0], w1 = s32[1], w2 = s32[2];
    auto sb = [&](int i) -> int { return (int) (((i < 4 ? w0 : i < 8 ? w1 : w2) >> (8 * (i & 3))) & 255u); };
    int scl, ml, sch, mh;
    {
        const int a0 = 2 * j, a1 = 2 * j + 1;
        if (a0 < 4) { scl = sb(a0) & 63; ml = sb(a0 + 4) & 63; }
        else { scl = (sb(a0 + 4) & 15) | ((sb(a0 - 4) >> 6) << 4); ml = (sb(a0 + 4) >> 4) | ((sb(a0) >> 6) << 4); }
        if (a1 < 4) { sch = sb(a1) & 63; mh = sb(a1 + 4) & 63; }
        else { sch = (sb(a1 + 4) & 15) | ((sb(a1 - 4) >> 6) << 4); mh = (sb(a1 + 4) >> 4) | ((sb(a1) >> 6) << 4); }
    }
    const float dl = xd[vl >> 5], dh = xd[vh >> 5];
    const float d = h2f(*(const uint16_t *) b), dm = h2f(*(const uint16_t *) (b + 2));
    return d * (scl * dl * (float) al + sch * dh * (float) ah) - dm * (ml * dl * (float) xs[vl >> 4] + mh * dh * (float) xs[vh >> 4]);
}


// x as int8 in blocks of 32: xq [n], xd the scale a 32 [n / 32], xs the int8 sum a 16 [n / 16]; a wave a block
__global__ void k_quant_x8(const float * x, int n, int8_t * xq, float * xd, int * xs) {
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32;
    if (b * 32 >= n) {
        return;
    }
    const float v = x[b * 32 + l];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor(a, o, 32));
    }
    const float d = a / 127.0f;
    const int q = d > 0.0f ? (int) rintf(v / d) : 0;
    xq[b * 32 + l] = (int8_t) q;
    int sm = q;
    for (int o = 8; o > 0; o >>= 1) {
        sm += __shfl_xor(sm, o, 32);
    }
    if (l == 0) {
        xd[b] = d;
    }
    if (l % 16 == 0) {
        xs[b * 2 + l / 16] = sm;
    }
}

// y = W x for Q3_K / Q4_K rows from the int8 x (k_quant_x8): 8 waves take ROWS rows each, their (row, item) pairs
// dealt over the lanes; x is read from memory (the cache holds it: group memory would put a wave's 16-byte reads on
// the same banks)
template <bool Q3, int ROWS>
__global__ void __launch_bounds__(256) k_gemv_i8(const uint8_t * w, uint64_t rb, int n_in, int n_out, const int8_t * xq,
                                                 const float * xd, const int * xs, float * y) {
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    const int r0 = (blockIdx.x * (blockDim.x / warpSize) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    const int NI = (n_in / 256) * (Q3 ? 4 : 8);
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        acc[q] = 0.0f;
    }
    for (int it = lane; it < ROWS * NI; it += warpSize) {
        const int r = it / NI, ii = it - r * NI;
        if (r0 + r >= n_out) {
            break;
        }
        const int blk = Q3 ? ii >> 2 : ii >> 3;
        const uint8_t * bp = w + (uint64_t) (r0 + r) * rb + (uint64_t) blk * (Q3 ? 110 : 144);
        const float d = Q3 ? q3k_item_i8(bp, ii & 3, xq + 256 * blk, xd + 8 * blk, xs + 16 * blk)
                           : q4k_item_i8(bp, ii & 7, xq + 256 * blk, xd + 8 * blk, xs + 16 * blk);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            acc[q] += q == r ? d : 0.0f;
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) {
            y[r0 + q] = o;
        }
    }
}

// y[j] = W x[j] for NX inputs at once (a verify step's few): the weight block read once from memory, its items
// dotted with each input's int8 codes (the repeats hit the cache)
template <bool Q3, int ROWS, int NX>
__global__ void __launch_bounds__(256) k_gemv_i8n(const uint8_t * w, uint64_t rb, int n_in, int n_out,
                                                  const int8_t * xq, const float * xd, const int * xs, float * y,
                                                  int ldy) {
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    const int r0 = (blockIdx.x * (blockDim.x / warpSize) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    const int NI = (n_in / 256) * (Q3 ? 4 : 8);
    float acc[NX][ROWS];
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            acc[j][q] = 0.0f;
        }
    }
    for (int it = lane; it < ROWS * NI; it += warpSize) {
        const int r = it / NI, ii = it - r * NI;
        if (r0 + r >= n_out) {
            break;
        }
        const int blk = Q3 ? ii >> 2 : ii >> 3;
        const uint8_t * bp = w + (uint64_t) (r0 + r) * rb + (uint64_t) blk * (Q3 ? 110 : 144);
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int8_t * xj = xq + (size_t) j * n_in + 256 * blk;
            const float * dj = xd + (size_t) j * (n_in / 32) + 8 * blk;
            const int * sj = xs + (size_t) j * (n_in / 16) + 16 * blk;
            const float d = Q3 ? q3k_item_i8(bp, ii & 3, xj, dj, sj) : q4k_item_i8(bp, ii & 7, xj, dj, sj);
#pragma unroll
            for (int q = 0; q < ROWS; ++q) {
                acc[j][q] += q == r ? d : 0.0f;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            const float o = wsum(acc[j][q]);
            if (lane == 0 && r0 + q < n_out) {
                y[(size_t) j * ldy + r0 + q] = o;
            }
        }
    }
}

// a dense product at one input (decode): y[r] = W[r] . x for Q3_K / Q4_K rows, 8 waves a work-group, ROWS rows a
// wave with the (row, segment) pairs dealt over the lanes
template <bool Q3, int ROWS>
__global__ void __launch_bounds__(256) k_gemv1(const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x,
                                               float * y) {
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    const int r0 = (blockIdx.x * (blockDim.x / warpSize) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    const int S = n_in / 16;
    const uint8_t * base = w + (uint64_t) r0 * rb;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        acc[q] = 0.0f;
    }
    for (int it = lane; it < ROWS * S; it += warpSize) {
        const int r = it / S, sg = it - r * S;
        if (r0 + r >= n_out) {
            break;
        }
        const float4 * x4 = (const float4 *) (x + sg * 16);
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
        float v[16];
        if (Q3) {
            q3k_16g(base + (uint64_t) r * rb + (sg / 16) * 110, (sg % 16) * 16, v);
        } else {
            q4k_16(base + (uint64_t) r * rb + (sg / 16) * 144, (sg % 16) * 16, v);
        }
        const float d = v[0] * a0.x + v[1] * a0.y + v[2] * a0.z + v[3] * a0.w + v[4] * a1.x + v[5] * a1.y +
                        v[6] * a1.z + v[7] * a1.w + v[8] * a2.x + v[9] * a2.y + v[10] * a2.z + v[11] * a2.w +
                        v[12] * a3.x + v[13] * a3.y + v[14] * a3.z + v[15] * a3.w;
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            acc[q] += q == r ? d : 0.0f;
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) {
            y[r0 + q] = o;
        }
    }
}

__global__ void k_table_set(const uint8_t ** tab, const int32_t * idx, const uint8_t * const * val, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tab[idx[i]] = val[i];
    }
}

#define NC_MOE_TYPES(X) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(Q4_0) X(MXFP4)

unsigned blocks(int64_t n, int b) { return (unsigned) ((n + b - 1) / b); }

}  // namespace

void hc_read(void * st, const float * S, int T, int hc, int E, const float * w, const float * norm, float eps,
             float * x) {
    NC_LAUNCH(k_hc_read, dim3(T), dim3(256), S, hc, E, w, norm, eps, x);
}
void hc_read2(void * st, const float * S, int T, int hc, int E, const float * w1, const float * norm1, float * x1,
              const float * w2, const float * norm2, float * x2, float eps) {
    NC_LAUNCH(k_hc_read2, dim3(T), dim3(256), S, hc, E, w1, norm1, x1, w2, norm2, x2, eps);
}
void hc_write(void * st, float * S, int T, int hc, int E, const float * mix, const float * w, const float * u) {
    NC_LAUNCH(k_hc_write, dim3(blocks((int64_t) T * E, 256)), dim3(256), S, T, hc, E, mix, w, u);
}
void hc_write_read(void * st, float * S, int T, int hc, int E, const float * mix, const float * ww, const float * u,
                   const float * wr, const float * norm, float eps, float * x) {
    NC_LAUNCH(k_hc_write_read, dim3(T), dim3(256), S, hc, E, mix, ww, u, wr, norm, eps, x);
}
void hc_write_read2(void * st, float * S, int T, int hc, int E, const float * mix, const float * ww, const float * u,
                    const float * wr1, const float * norm1, float * x1, const float * wr2, const float * norm2,
                    float * x2, float eps) {
    NC_LAUNCH(k_hc_write_read2, dim3(T), dim3(256), S, hc, E, mix, ww, u, wr1, norm1, x1, wr2, norm2, x2, eps);
}
__global__ void k_concat_rows(const float * a, const float * b, int E, float * out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2 * E) {
        out[(size_t) t * 2 * E + i] = i < E ? a[(size_t) t * E + i] : b[(size_t) t * E + i - E];
    }
}
void concat_rows(void * st, const float * a, const float * b, int T, int E, float * out) {
    NC_LAUNCH(k_concat_rows, dim3(blocks(2 * E, 256), T), dim3(256), a, b, E, out);
}
void hc_fill(void * st, float * S, int T, int hc, int E, const float * e) {
    NC_LAUNCH(k_hc_fill, dim3(blocks((int64_t) T * E, 256)), dim3(256), S, T, hc, E, e);
}
void conv_silu(void * st, const float * x, int T, int C, int K, float * state, const float * w, float * out) {
    if (K < 2 || K > 8) {
        throw std::runtime_error("nemochonk gpu: conv_silu takes kernels of 2 to 8");
    }
    if (T >= 64) {
        NC_LAUNCH(k_conv_silu_par, dim3(blocks(C, 256), blocks(T, 32)), dim3(256), x, T, C, K, state, w, out);
        NC_LAUNCH(k_conv_state_upd, dim3(blocks(C, 256)), dim3(256), x, T, C, K, state);
        return;
    }
    NC_LAUNCH(k_conv_silu, dim3(blocks(C, 256)), dim3(256), x, T, C, K, state, w, out);
}

// The recurrence with the rows of a column split too: G lanes share a column (D/G rows each) and sum their parts by
// shuffles, so a head's columns take G times the lanes and each lane's chain of products is G times shorter. The
// keys and queries are normalised in registers (each lane loads its own rows), no LDS.
template <int D, int G>
__global__ void __launch_bounds__(32) k_gdp_scan3(const float * mixed, int T, int C, int h, int v, int r,
                                                  const float * beta_raw, const float * alpha_raw, const float * dt_b,
                                                  const float * ssm_a, float decay_min, float * S, float * out,
                                                  float * hist) {
    constexpr int RP = D / G, CW = 32 / G;
    const int hd = blockIdx.x, lane = threadIdx.x, c = lane / G, rg = lane % G;
    const int j = blockIdx.y * CW + c;
    const bool live = j < v;
    float s[RP];
    float * Sh = S + (size_t) hd * D * D;
#pragma unroll
    for (int p = 0; p < RP; ++p) {
        s[p] = live ? Sh[(size_t) (rg * RP + p) * D + j] : 0.0f;
    }
    auto gsum = [](float x) {
#pragma unroll
        for (int o = G / 2; o > 0; o >>= 1) {
            x += __shfl_xor(x, o, 32);
        }
        return x;
    };
    const int nq = h * D, nk = h * D * r;
    const float scale = rsqrtf((float) D);
    const float dtb = dt_b[hd], sa = ssm_a[hd];
    for (int t = 0; t < T; ++t) {
        const float * mt = mixed + (size_t) t * C;
        float g = d_softplus(alpha_raw[(size_t) t * h + hd] + dtb) * sa;
        if (decay_min < 0.0f) {
            g = fminf(0.0f, fmaxf(decay_min, g));
        }
        for (int st = 0; st < r; ++st) {
            const float * kp = mt + nq + (st * h + hd) * D + rg * RP;
            float kv[RP], ss = 0.0f;
#pragma unroll
            for (int p = 0; p < RP; ++p) {
                kv[p] = kp[p];
                ss += kv[p] * kv[p];
            }
            const float kn = rsqrtf(gsum(ss) + 1e-6f);
            const float vv = live ? mt[nq + nk + (st * h + hd) * v + j] : 0.0f;
            const float bt = d_sigmoid(beta_raw[(size_t) t * h * r + st * h + hd]);
            if (st == 0) {
                const float e = expf(g);
#pragma unroll
                for (int p = 0; p < RP; ++p) {
                    s[p] *= e;
                }
            }
            float a = 0.0f;
#pragma unroll
            for (int p = 0; p < RP; ++p) {
                kv[p] *= kn;
                a += s[p] * kv[p];
            }
            const float delta = (vv - gsum(a)) * bt;
#pragma unroll
            for (int p = 0; p < RP; ++p) {
                s[p] += kv[p] * delta;
            }
        }
        const float * qp = mt + hd * D + rg * RP;
        float qv[RP], ss = 0.0f, a = 0.0f;
#pragma unroll
        for (int p = 0; p < RP; ++p) {
            qv[p] = qp[p];
            ss += qv[p] * qv[p];
            a += s[p] * qv[p];
        }
        const float qn = rsqrtf(gsum(ss) + 1e-6f);
        a = gsum(a);
        if (live && rg == 0) {
            out[((size_t) t * h + hd) * v + j] = a * qn * scale;
        }
        if (hist && live && t + 1 < T) {
            // the state after input t (a verify window's cut back to t + 1 inputs): the live columns
            float * hp = hist + ((size_t) t * h + hd) * D * v;
#pragma unroll
            for (int p = 0; p < RP; ++p) {
                hp[(size_t) (rg * RP + p) * v + j] = s[p];
            }
        }
    }
    if (live) {
#pragma unroll
        for (int p = 0; p < RP; ++p) {
            Sh[(size_t) (rg * RP + p) * D + j] = s[p];
        }
    }
}

__global__ void k_hist_restore(const float * hist, float * S, int D, int v) {
    const int hd = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D * v) {
        S[((size_t) hd * D + i / v) * D + i % v] = hist[(size_t) hd * D * v + i];
    }
}
void gdp_hist_restore(void * st, const float * hist, float * S, int h, int d, int v) {
    NC_LAUNCH(k_hist_restore, dim3(blocks(d * v, 256), h), dim3(256), hist, S, d, v);
}
// the conv window after `keep` of a step's inputs: the last K - 1 rows of [the window before ; x rows 0 .. keep-1]
__global__ void k_conv_rebuild(const float * old, const float * x, int keep, int C, int K, float * state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    // the window [old rows 0 .. K-2, x rows 0 .. keep-1]: its last K - 1 entries are keep .. keep + K - 2
    for (int k = 0; k < K - 1; ++k) {
        const int pos = keep + k;
        state[(size_t) k * C + c] = pos < K - 1 ? old[(size_t) pos * C + c] : x[(size_t) (pos - (K - 1)) * C + c];
    }
}
void conv_rebuild(void * st, const float * old, const float * x, int keep, int C, int K, float * state) {
    NC_LAUNCH(k_conv_rebuild, dim3(blocks(C, 256)), dim3(256), old, x, keep, C, K, state);
}
// the top entry of a row, its index and the softmax's sum (one work-group): out = [index, max, sum exp(l - max)]
__global__ void k_top1(const float * l, int n, float * out) {
    __shared__ float bm[1024];
    __shared__ int bi[1024];
    float m = -INFINITY;
    int mi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (l[i] > m) {
            m = l[i];
            mi = i;
        }
    }
    bm[threadIdx.x] = m;
    bi[threadIdx.x] = mi;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) {
            const float m2 = bm[threadIdx.x + o];
            const int i2 = bi[threadIdx.x + o];
            if (m2 > bm[threadIdx.x] || (m2 == bm[threadIdx.x] && i2 < bi[threadIdx.x])) {
                bm[threadIdx.x] = m2;
                bi[threadIdx.x] = i2;
            }
        }
        __syncthreads();
    }
    const float mx = bm[0];
    const int ix = bi[0];
    __syncthreads();
    float z = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        z += __expf(l[i] - mx);
    }
    bm[threadIdx.x] = z;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) {
            bm[threadIdx.x] += bm[threadIdx.x + o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[0] = (float) ix;
        out[1] = mx;
        out[2] = bm[0];
    }
}
void top1(void * st, const float * l, int n, float * out) {
    NC_LAUNCH(k_top1, dim3(1), dim3(1024), l, n, out);
}
// Fused causal conv1d (K=4) + SiLU + L2-norm + exact GDP recurrence (NW=8, G=16, BT=8, 96 blocks = 256T).
// Eliminates writing and re-reading b_.mixed (~8.86 GB across 32 layers) with exact FP32 parity (~1.9e-8 max diff).
__global__ void __launch_bounds__(256) k_gdp_conv_scan4(const float * __restrict__ qkv,
                                                        const float * __restrict__ conv_st,
                                                        const float * __restrict__ conv_w, int T, int C, int h, int v,
                                                        const float * __restrict__ beta_raw,
                                                        const float * __restrict__ alpha_raw,
                                                        const float * __restrict__ dt_b,
                                                        const float * __restrict__ ssm_a, float decay_min,
                                                        float * __restrict__ S, float * __restrict__ out) {
    constexpr int D = 128, G = 16, BT = 8, VBLK = 16;
    constexpr int RP = D / G;     // 8
    constexpr int RP4 = RP / 4;   // 2
    constexpr int CW_W = 32 / G;  // 2

    const int hd = blockIdx.x;
    const int v0 = blockIdx.y * VBLK;
    const int tid = threadIdx.x, w = wave_id(), lane = tid & 31;
    const int rg = lane & 15;
    const int cg = lane >> 4;
    const int lc = w * CW_W + cg;
    const int gc = v0 + lc;
    const bool live = gc < v;

    __shared__ float smK[BT][3][D];
    __shared__ float smQ[BT][D];
    __shared__ float smV[BT][3][VBLK];
    __shared__ float smE[BT];
    __shared__ float smB[BT][3];
    __shared__ float smO[BT][VBLK];

    const int nq = h * D, nk = h * D * 3;
    const float scale = rsqrtf((float) D);
    const float dtb = dt_b[hd], sa = ssm_a[hd];

    // Persistent conv weights & rolling 3-row halo in registers per wave (zero LDS/VRAM halo traffic).
    float4 cw0 = {}, cw1 = {}, cw2 = {}, cw3 = {};
    float4 cp0 = {}, cp1 = {}, cp2 = {};
    float  vw0 = 0, vw1 = 0, vw2 = 0, vw3 = 0, vp0 = 0, vp1 = 0, vp2 = 0;
    int ch_off = 0;
    if (w == 0) {
        ch_off = hd * D + lane * 4;
    } else if (w <= 3) {
        ch_off = nq + ((w - 1) * h + hd) * D + lane * 4;
    } else if (w <= 6) {
        ch_off = nq + nk + ((w - 4) * h + hd) * v + v0 + lane;
    }
    if (w <= 3) {
        const float4 wa = *(const float4 *) (conv_w + (size_t) (ch_off + 0) * 4);
        const float4 wb = *(const float4 *) (conv_w + (size_t) (ch_off + 1) * 4);
        const float4 wc = *(const float4 *) (conv_w + (size_t) (ch_off + 2) * 4);
        const float4 wd = *(const float4 *) (conv_w + (size_t) (ch_off + 3) * 4);
        cw0 = make_float4(wa.x, wb.x, wc.x, wd.x);
        cw1 = make_float4(wa.y, wb.y, wc.y, wd.y);
        cw2 = make_float4(wa.z, wb.z, wc.z, wd.z);
        cw3 = make_float4(wa.w, wb.w, wc.w, wd.w);
        cp0 = *(const float4 *) (conv_st + (size_t) 0 * C + ch_off);
        cp1 = *(const float4 *) (conv_st + (size_t) 1 * C + ch_off);
        cp2 = *(const float4 *) (conv_st + (size_t) 2 * C + ch_off);
    } else if (w <= 6 && lane < VBLK && v0 + lane < v) {
        const float4 wv = *(const float4 *) (conv_w + (size_t) ch_off * 4);
        vw0 = wv.x; vw1 = wv.y; vw2 = wv.z; vw3 = wv.w;
        vp0 = conv_st[(size_t) 0 * C + ch_off];
        vp1 = conv_st[(size_t) 1 * C + ch_off];
        vp2 = conv_st[(size_t) 2 * C + ch_off];
    }

    float4 s[RP4];
    float * Sh = S + (size_t) hd * D * D;
#pragma unroll
    for (int p = 0; p < RP4; ++p) {
        const int r0 = rg * RP + p * 4;
        if (live) {
            s[p] = make_float4(Sh[(size_t) (r0 + 0) * D + gc], Sh[(size_t) (r0 + 1) * D + gc],
                               Sh[(size_t) (r0 + 2) * D + gc], Sh[(size_t) (r0 + 3) * D + gc]);
        } else {
            s[p] = make_float4(0, 0, 0, 0);
        }
    }

    auto gsum = [](float x) {
#pragma unroll
        for (int o = G / 2; o > 0; o >>= 1) x += __shfl_xor(x, o, 32);
        return x;
    };

    for (int t0 = 0; t0 < T; t0 += BT) {
        const int nt = min(BT, T - t0);
        if (w <= 3) {
            for (int lt = 0; lt < nt; ++lt) {
                const float4 xv = *(const float4 *) (qkv + (size_t) (t0 + lt) * C + ch_off);
                float4 a;
                a.x = d_silu(fmaf(xv.x, cw3.x, fmaf(cp2.x, cw2.x, fmaf(cp1.x, cw1.x, cp0.x * cw0.x))));
                a.y = d_silu(fmaf(xv.y, cw3.y, fmaf(cp2.y, cw2.y, fmaf(cp1.y, cw1.y, cp0.y * cw0.y))));
                a.z = d_silu(fmaf(xv.z, cw3.z, fmaf(cp2.z, cw2.z, fmaf(cp1.z, cw1.z, cp0.z * cw0.z))));
                a.w = d_silu(fmaf(xv.w, cw3.w, fmaf(cp2.w, cw2.w, fmaf(cp1.w, cw1.w, cp0.w * cw0.w))));
                cp0 = cp1; cp1 = cp2; cp2 = xv;
                float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
                const float inv = (w == 0) ? (rsqrtf(ss + 1e-6f) * scale) : rsqrtf(ss + 1e-6f);
                const float4 nv = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
                if (w == 0) *(float4 *) (&smQ[lt][lane * 4]) = nv;
                else        *(float4 *) (&smK[lt][w - 1][lane * 4]) = nv;
            }
        } else if (w <= 6) {
            if (lane < VBLK) {
                const bool vlive = (v0 + lane) < v;
                for (int lt = 0; lt < nt; ++lt) {
                    const float xv = vlive ? qkv[(size_t) (t0 + lt) * C + ch_off] : 0.0f;
                    const float a = vlive ? d_silu(fmaf(xv, vw3, fmaf(vp2, vw2, fmaf(vp1, vw1, vp0 * vw0)))) : 0.0f;
                    vp0 = vp1; vp1 = vp2; vp2 = xv;
                    smV[lt][w - 4][lane] = a;
                }
            }
        } else {
            if (lane < nt) {
                const int gt = t0 + lane;
                float g = d_softplus(alpha_raw[(size_t) gt * h + hd] + dtb) * sa;
                if (decay_min < 0.0f) g = fminf(0.0f, fmaxf(decay_min, g));
                smE[lane] = expf(g);
            }
            if (lane < nt * 3) {
                const int lt = lane / 3, st = lane - lt * 3;
                smB[lt][st] = d_sigmoid(beta_raw[(size_t) (t0 + lt) * h * 3 + st * h + hd]);
            }
        }
        __syncthreads();

        for (int lt = 0; lt < nt; ++lt) {
            const float ee = smE[lt];
#pragma unroll
            for (int p = 0; p < RP4; ++p) { s[p].x *= ee; s[p].y *= ee; s[p].z *= ee; s[p].w *= ee; }
#pragma unroll
            for (int st = 0; st < 3; ++st) {
                const float bt = smB[lt][st];
                const float4 * kp = (const float4 *) (&smK[lt][st][rg * RP]);
                float4 kv[RP4];
                float a = 0.0f;
#pragma unroll
                for (int p = 0; p < RP4; ++p) {
                    kv[p] = kp[p];
                    a = fmaf(s[p].x, kv[p].x, fmaf(s[p].y, kv[p].y, fmaf(s[p].z, kv[p].z, fmaf(s[p].w, kv[p].w, a))));
                }
                const float delta = (smV[lt][st][lc] - gsum(a)) * bt;
#pragma unroll
                for (int p = 0; p < RP4; ++p) {
                    s[p].x = fmaf(kv[p].x, delta, s[p].x); s[p].y = fmaf(kv[p].y, delta, s[p].y);
                    s[p].z = fmaf(kv[p].z, delta, s[p].z); s[p].w = fmaf(kv[p].w, delta, s[p].w);
                }
            }
            const float4 * qp = (const float4 *) (&smQ[lt][rg * RP]);
            float a = 0.0f;
#pragma unroll
            for (int p = 0; p < RP4; ++p) {
                const float4 qv = qp[p];
                a = fmaf(s[p].x, qv.x, fmaf(s[p].y, qv.y, fmaf(s[p].z, qv.z, fmaf(s[p].w, qv.w, a))));
            }
            a = gsum(a);
            if (rg == 0) smO[lt][lc] = a;
        }
        __syncthreads();
        if (tid < nt * 4) {
            const int lt = tid >> 2, c4 = tid & 3;
            if (v0 + c4 * 4 + 3 < v) {
                *(float4 *) (out + ((size_t) (t0 + lt) * h + hd) * v + v0 + c4 * 4) = *(const float4 *) (&smO[lt][c4 * 4]);
            }
        }
    }

    if (live) {
#pragma unroll
        for (int p = 0; p < RP4; ++p) {
            const int r0 = rg * RP + p * 4;
            Sh[(size_t) (r0 + 0) * D + gc] = s[p].x; Sh[(size_t) (r0 + 1) * D + gc] = s[p].y;
            Sh[(size_t) (r0 + 2) * D + gc] = s[p].z; Sh[(size_t) (r0 + 3) * D + gc] = s[p].w;
        }
    }
}

bool gdp_conv_scan(void * st, const float * qkv, int T, int C, int K, float * conv_state, const float * conv_w,
                   int h, int d, int v, int r, const float * beta_raw, const float * alpha_raw, const float * dt_b,
                   const float * ssm_a, float decay_min, float * S, float * out) {
    static const bool on = !std::getenv("NC_PREFILL_CANON") || std::atoi(std::getenv("NC_PREFILL_CANON")) == 0;
    if (!on || T < 64 || K != 4 || d != 128 || v != 64 || r != 3 || (C & 3) != 0) {
        return false;
    }
    NC_LAUNCH(k_gdp_conv_scan4, dim3(h, (v + 15) / 16), dim3(256), qkv, conv_state, conv_w, T, C, h, v, beta_raw,
              alpha_raw, dt_b, ssm_a, decay_min, S, out);
    NC_LAUNCH(k_conv_state_upd, dim3(blocks(C, 256)), dim3(256), qkv, T, C, K, conv_state);
    return true;
}

void gdp_scan(void * st, const float * mixed, int T, int C, int h, int d, int v, int r, const float * beta_raw,
              const float * alpha_raw, const float * dt_b, const float * ssm_a, float decay_min, float * S, float * out,
              float * hist) {
    if (d != 128) {
        throw std::runtime_error("nemochonk gpu: gdp_scan is built for a state of 128");
    }
    static const int scan = std::getenv("NC_SCAN") ? std::atoi(std::getenv("NC_SCAN")) : 3;
    if (scan == 3 || scan == 4 || scan == 8) {
        if (scan == 4) {
            NC_LAUNCH((k_gdp_scan3<128, 4>), dim3(h, (v + 7) / 8), dim3(32), mixed, T, C, h, v, r, beta_raw, alpha_raw,
                      dt_b, ssm_a, decay_min, S, out, hist);
        } else if (scan == 8) {
            NC_LAUNCH((k_gdp_scan3<128, 16>), dim3(h, (v + 1) / 2), dim3(32), mixed, T, C, h, v, r, beta_raw,
                      alpha_raw, dt_b, ssm_a, decay_min, S, out, hist);
        } else {
            NC_LAUNCH((k_gdp_scan3<128, 8>), dim3(h, (v + 3) / 4), dim3(32), mixed, T, C, h, v, r, beta_raw, alpha_raw,
                      dt_b, ssm_a, decay_min, S, out, hist);
        }
        return;
    }
    if (hist) {
        throw std::runtime_error("nemochonk gpu: a verify window's states need the default scan (NC_SCAN=3, 4 or 8)");
    }
    if (scan != 1 && !std::getenv("NC_SCAN1")) {
        NC_LAUNCH(k_gdp_scan2<128>, dim3(h, (v + 31) / 32), dim3(32), mixed, T, C, h, v, r, beta_raw, alpha_raw, dt_b,
                  ssm_a, decay_min, S, out);
        return;
    }
    NC_LAUNCH(k_gdp_scan<128>, dim3(h), dim3(128), mixed, T, C, h, v, r, beta_raw, alpha_raw, dt_b, ssm_a, decay_min,
              S, out);
}
void gate_norm(void * st, float * o, const float * gate, int T, int h, int v, const float * norm, float eps) {
    NC_LAUNCH(k_gate_norm, dim3(T * h), dim3(64), o, gate, h, v, norm, eps);
}
void layer_norm(void * st, const float * x, int ldx, float * y, int T, int n, const float * w, const float * b,
                float eps) {
    NC_LAUNCH(k_layer_norm, dim3(T), dim3(256), x, ldx, y, n, w, b, eps);
}
void relu2(void * st, float * u, int64_t n, float c) {
    NC_LAUNCH(k_relu2, dim3(blocks(n, 256)), dim3(256), u, n, c);
}
void add(void * st, float * y, const float * a, int64_t n) {
    NC_LAUNCH(k_add, dim3(blocks(n, 256)), dim3(256), y, a, n);
}

// ---- prompt attention, flash form on the matrix units (gfx11 WMMA, wave32)
// A work-group of 4 waves takes 4 inputs (a wave an input, its 16 heads the rows of one 16 x 16 tile; the heads share
// the one K/V head). The keys go by tiles of 16 through LDS as F16 (the int8 values times their scales); per tile
// S = Q K^T (16 products), the online softmax on S's rows, O += P V (16 products: V's tile transposed in LDS).
// keep (or nullptr): the indexer's choice per input and key; a tile none of the 4 inputs keeps is skipped.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || !defined(__HIP_DEVICE_COMPILE__)
#define NC_FLASH_OK 1
#endif
typedef _Float16 nc_h16 __attribute__((ext_vector_type(16)));
typedef float nc_f8 __attribute__((ext_vector_type(8)));
constexpr int FL_D = 256, FL_H = 16, FL_W = 4, FL_KT = 16, FL_QS = FL_D + 8, FL_VS = FL_KT + 8;
__global__ void __launch_bounds__(128) k_attn_flash(const float * q, int T, const int8_t * K, const float * ks,
                                                    const int8_t * V, const float * vs, int n0, float scale,
                                                    const uint8_t * keep, int ldk, float * out) {
#ifdef NC_FLASH_OK
    __shared__ _Float16 Qs[FL_W][FL_H][FL_QS];
    __shared__ _Float16 Ks[FL_KT][FL_QS];
    __shared__ _Float16 Vt[FL_D][FL_VS];
    __shared__ _Float16 Ps[FL_W][FL_H][FL_VS];
    __shared__ int skip;
    const int tid = threadIdx.x, w = tid / 32, l = tid % 32, hi = l / 16, c16 = l % 16;
    const int t0 = blockIdx.x * FL_W, t = t0 + w;
    const bool tok = t < T;
    // Q, scaled, as F16
    for (int i = tid; i < FL_W * FL_H * FL_D; i += 128) {
        const int ww = i / (FL_H * FL_D), r = i % (FL_H * FL_D);
        const int tt = t0 + ww;
        Qs[ww][r / FL_D][r % FL_D] = (_Float16) (tt < T ? q[(size_t) tt * FL_H * FL_D + r] * scale : 0.0f);
    }
    nc_f8 o[FL_D / 16];
#pragma unroll
    for (int n = 0; n < FL_D / 16; ++n) {
        o[n] = nc_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float m[8], lsum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -INFINITY;
        lsum[i] = 0.0f;
    }
    const int jlast = n0 + min(T, t0 + FL_W) - 1;  // the block's last key
    const int jmine = n0 + t;                       // this wave's
    for (int j0 = 0; j0 <= jlast; j0 += FL_KT) {
        __syncthreads();
        if (keep) {
            if (tid == 0) {
                skip = 1;
            }
            __syncthreads();
            if (tid < FL_W * FL_KT) {
                const int ww = tid / FL_KT, j = j0 + tid % FL_KT;
                if (t0 + ww < T && j <= n0 + t0 + ww && keep[(size_t) (t0 + ww) * ldk + j]) {
                    skip = 0;
                }
            }
            __syncthreads();
            if (skip) {
                continue;
            }
        }
        // the K and V tiles: a thread 32 values of a key
        {
            const int kk = tid / 8, d0 = (tid % 8) * 32, j = j0 + kk;
            const bool ok = j <= jlast;
            const float sk = ok ? ks[j] : 0.0f, sv = ok ? vs[j] : 0.0f;
            const int8_t * kr = K + (size_t) j * FL_D + d0;
            const int8_t * vr = V + (size_t) j * FL_D + d0;
#pragma unroll
            for (int p = 0; p < 32; p += 16) {
                int4 kq = ok ? *(const int4 *) (kr + p) : int4{0, 0, 0, 0};
                int4 vq = ok ? *(const int4 *) (vr + p) : int4{0, 0, 0, 0};
                const int8_t * kb = (const int8_t *) &kq;
                const int8_t * vb = (const int8_t *) &vq;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    Ks[kk][d0 + p + e] = (_Float16) ((float) kb[e] * sk);
                    Vt[d0 + p + e][kk] = (_Float16) ((float) vb[e] * sv);
                }
            }
        }
        __syncthreads();
        // S = Q K^T: rows the heads, columns the tile's keys
        nc_f8 sacc = nc_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < FL_D / 16; ++kk) {
            nc_h16 a, b;
            __builtin_memcpy(&a, &Qs[w][c16][kk * 16], 32);
            __builtin_memcpy(&b, &Ks[c16][kk * 16], 32);
            sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sacc);
        }
        const int j = j0 + c16;
        bool live = tok && j <= jmine;
        if (live && keep) {
            live = keep[(size_t) t * ldk + j] != 0;
        }
        float alpha[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sv2 = live ? sacc[i] : -INFINITY;
            float mx = sv2;
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, x, 32));
            }
            const float mn = fmaxf(m[i], mx);
            const float pe = mn == -INFINITY ? 0.0f : __expf(sv2 - mn);
            alpha[i] = mn == -INFINITY ? 1.0f : __expf(m[i] - mn);
            float ps = pe;
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) {
                ps += __shfl_xor(ps, x, 32);
            }
            lsum[i] = lsum[i] * alpha[i] + ps;
            m[i] = mn;
            Ps[w][2 * i + hi][c16] = (_Float16) pe;
        }
#pragma unroll
        for (int n = 0; n < FL_D / 16; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[n][i] *= alpha[i];
            }
        }
        __syncthreads();  // (Ps within the wave; the barrier also orders it)
        nc_h16 pa;
        __builtin_memcpy(&pa, &Ps[w][c16][0], 32);
#pragma unroll
        for (int n = 0; n < FL_D / 16; ++n) {
            nc_h16 b;
            __builtin_memcpy(&b, &Vt[n * 16 + c16][0], 32);
            o[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, b, o[n]);
        }
    }
    if (tok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float inv = lsum[i] > 0.0f ? 1.0f / lsum[i] : 0.0f;
            const int h = 2 * i + hi;
#pragma unroll
            for (int n = 0; n < FL_D / 16; ++n) {
                out[((size_t) t * FL_H + h) * FL_D + n * 16 + c16] = o[n][i] * inv;
            }
        }
    }
#endif
}

// Pure-FP32 RDNA 2 Flash Attention for MQA (H = 16, D = 256, H_kv = 1):
// 4 tokens (64 query rows) per 256-thread block (16x16 grid -> 4x4 register micro-tile with float4 ds_read_b128),
// tiled over 64 keys per iteration with XOR bank-conflict-free LDS (32 KiB exact). Pure FP32 math, zero spills.
__global__ void __launch_bounds__(256, 2) k_attn_flash_rdna2(const float * __restrict__ q, int T,
                                                          const int8_t * __restrict__ K, const float * __restrict__ ks,
                                                          const int8_t * __restrict__ V, const float * __restrict__ vs,
                                                          int n0, float scale, const uint8_t * __restrict__ keep,
                                                          int ldk, float * __restrict__ out) {
    constexpr int BT = 4, H = 16, BK = 64, D = 256;
    __shared__ float smA[64][64];  // 16 KiB: smQ[32][64] + smK[32][64] during QK; smP[64][64] during PV
    __shared__ float smB[64][64];  // 16 KiB: smV[64][64] during PV (and skip flag during mask check)

    float (*smQ)[64] = (float (*)[64]) (&smA[0][0]);
    float (*smK)[64] = (float (*)[64]) (&smA[32][0]);
    float (*smP)[64] = smA;
    float (*smV)[64] = smB;

    const int tid = threadIdx.x;
    const int tr = tid >> 4;  // 0..15 (4 query rows: qr0 = tr * 4)
    const int tc = tid & 15;  // 0..15 (4 keys in QK, 4 dims per quarter in PV)
    const int qr0 = tr * 4;
    const int my_tt = tr >> 2;
    const int t0 = blockIdx.x * BT;
    const int my_t = t0 + my_tt;
    const int jlast = n0 + min(T, t0 + BT) - 1;
    const bool tok_live = my_t < T;
    const int jmine = n0 + my_t;

    float4 oq0[4] = {}, oq1[4] = {}, oq2[4] = {}, oq3[4] = {};
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float lsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int lq_r = tid >> 2;
    const int lq_c = tid & 3;
    const int lq_d = lq_c * 8;
    const int lq_r_sw = lq_r ^ (lq_c << 2);
    const int lqt = t0 + (lq_r >> 4), lqh = lq_r & 15;
    const float * q_row_ptr = (lqt < T) ? (q + ((size_t) lqt * H + lqh) * D + lq_d) : nullptr;
    const int lv_d = lq_c * 16;

    for (int j0 = 0; j0 <= jlast; j0 += BK) {
        if (keep) {
            if (tid == 0) *(int *) &smB[0][0] = 1;
            __syncthreads();
            const int tt = tid >> 6, jj = tid & 63;
            if (t0 + tt < T && j0 + jj <= n0 + t0 + tt && keep[(size_t) (t0 + tt) * ldk + j0 + jj]) {
                *(int *) &smB[0][0] = 0;
            }
            __syncthreads();
            if (*(int *) &smB[0][0]) continue;
            __syncthreads();
        }

        // Stage 1: S[64][64] = Q @ K^T via 4x4 micro-tile + float4 ds_read_b128
        float4 s[4] = {};
        const int gj = j0 + lq_r;
#pragma unroll 1
        for (int kk = 0; kk < D; kk += 32) {
            if (q_row_ptr) {
                const float4 q0 = *(const float4 *) (q_row_ptr + kk);
                const float4 q1 = *(const float4 *) (q_row_ptr + kk + 4);
                smQ[lq_d + 0][lq_r_sw] = q0.x; smQ[lq_d + 1][lq_r_sw] = q0.y;
                smQ[lq_d + 2][lq_r_sw] = q0.z; smQ[lq_d + 3][lq_r_sw] = q0.w;
                smQ[lq_d + 4][lq_r_sw] = q1.x; smQ[lq_d + 5][lq_r_sw] = q1.y;
                smQ[lq_d + 6][lq_r_sw] = q1.z; smQ[lq_d + 7][lq_r_sw] = q1.w;
            } else {
                for (int u = 0; u < 8; ++u) smQ[lq_d + u][lq_r_sw] = 0.0f;
            }
            if (gj <= jlast) {
                const int2 kv = *(const int2 *) (K + (size_t) gj * D + kk + lq_d);
                const int8_t * kb = (const int8_t *) &kv;
#pragma unroll
                for (int u = 0; u < 8; ++u) smK[lq_d + u][lq_r_sw] = (float) kb[u];
            } else {
                for (int u = 0; u < 8; ++u) smK[lq_d + u][lq_r_sw] = 0.0f;
            }
            __syncthreads();
#pragma unroll 2
            for (int d = 0; d < 32; ++d) {
                const int sw = ((d >> 3) & 3) << 2;
                const float4 qv = *(const float4 *) (&smQ[d][qr0 ^ sw]);
                const float4 kv = *(const float4 *) (&smK[d][(tc * 4) ^ sw]);
                s[0].x = fmaf(qv.x, kv.x, s[0].x); s[0].y = fmaf(qv.x, kv.y, s[0].y);
                s[0].z = fmaf(qv.x, kv.z, s[0].z); s[0].w = fmaf(qv.x, kv.w, s[0].w);
                s[1].x = fmaf(qv.y, kv.x, s[1].x); s[1].y = fmaf(qv.y, kv.y, s[1].y);
                s[1].z = fmaf(qv.y, kv.z, s[1].z); s[1].w = fmaf(qv.y, kv.w, s[1].w);
                s[2].x = fmaf(qv.z, kv.x, s[2].x); s[2].y = fmaf(qv.z, kv.y, s[2].y);
                s[2].z = fmaf(qv.z, kv.z, s[2].z); s[2].w = fmaf(qv.z, kv.w, s[2].w);
                s[3].x = fmaf(qv.w, kv.x, s[3].x); s[3].y = fmaf(qv.w, kv.y, s[3].y);
                s[3].z = fmaf(qv.w, kv.z, s[3].z); s[3].w = fmaf(qv.w, kv.w, s[3].w);
            }
            __syncthreads();
        }

        // Stage 1.5: Online FP32 softmax across 16 sub-warp lanes x 4 keys = 64 keys (zero LDS barriers)
        const int jB = j0 + tc * 4;
        const float sc0 = (jB + 0 <= jlast) ? (ks[jB + 0] * scale) : 0.0f;
        const float sc1 = (jB + 1 <= jlast) ? (ks[jB + 1] * scale) : 0.0f;
        const float sc2 = (jB + 2 <= jlast) ? (ks[jB + 2] * scale) : 0.0f;
        const float sc3 = (jB + 3 <= jlast) ? (ks[jB + 3] * scale) : 0.0f;
        uint32_t lv_mask = 0;
        if (tok_live) {
            if (jB + 0 <= jmine && (!keep || keep[(size_t) my_t * ldk + jB + 0])) lv_mask |= 1u;
            if (jB + 1 <= jmine && (!keep || keep[(size_t) my_t * ldk + jB + 1])) lv_mask |= 2u;
            if (jB + 2 <= jmine && (!keep || keep[(size_t) my_t * ldk + jB + 2])) lv_mask |= 4u;
            if (jB + 3 <= jmine && (!keep || keep[(size_t) my_t * ldk + jB + 3])) lv_mask |= 8u;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float v0 = (lv_mask & 1u) ? s[r].x * sc0 : -INFINITY;
            const float v1 = (lv_mask & 2u) ? s[r].y * sc1 : -INFINITY;
            const float v2 = (lv_mask & 4u) ? s[r].z * sc2 : -INFINITY;
            const float v3 = (lv_mask & 8u) ? s[r].w * sc3 : -INFINITY;
            float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
            for (int x = 8; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 16));
            const float mn = fmaxf(m[r], mx);
            const float p0 = (mn == -INFINITY) ? 0.0f : expf(v0 - mn);
            const float p1 = (mn == -INFINITY) ? 0.0f : expf(v1 - mn);
            const float p2 = (mn == -INFINITY) ? 0.0f : expf(v2 - mn);
            const float p3 = (mn == -INFINITY) ? 0.0f : expf(v3 - mn);
            const float alpha = (mn == -INFINITY) ? 1.0f : expf(m[r] - mn);
            float ps = (p0 + p1) + (p2 + p3);
#pragma unroll
            for (int x = 8; x > 0; x >>= 1) ps += __shfl_xor(ps, x, 16);
            lsum[r] = lsum[r] * alpha + ps;
            m[r] = mn;
            oq0[r].x *= alpha; oq0[r].y *= alpha; oq0[r].z *= alpha; oq0[r].w *= alpha;
            oq1[r].x *= alpha; oq1[r].y *= alpha; oq1[r].z *= alpha; oq1[r].w *= alpha;
            oq2[r].x *= alpha; oq2[r].y *= alpha; oq2[r].z *= alpha; oq2[r].w *= alpha;
            oq3[r].x *= alpha; oq3[r].y *= alpha; oq3[r].z *= alpha; oq3[r].w *= alpha;
            smP[tc * 4 + 0][qr0 + r] = p0;
            smP[tc * 4 + 1][qr0 + r] = p1;
            smP[tc * 4 + 2][qr0 + r] = p2;
            smP[tc * 4 + 3][qr0 + r] = p3;
        }

        // Stage 2: O += P @ V in 4 quarters of 64 dims via 4x4 micro-tile + float4 ds_read_b128
        const float vs_j = (gj <= jlast) ? vs[gj] : 0.0f;
#define NC_ATTN_PV_Q(OFF, OQ)                                                                                          \
    {                                                                                                                  \
        if (gj <= jlast) {                                                                                             \
            const int4 vq = *(const int4 *) (V + (size_t) gj * D + (OFF) + lv_d);                                      \
            const int8_t * vb = (const int8_t *) &vq;                                                                  \
            for (int u = 0; u < 16; ++u) smV[lq_r][lv_d + u] = (float) vb[u] * vs_j;                                   \
        } else {                                                                                                       \
            for (int u = 0; u < 16; ++u) smV[lq_r][lv_d + u] = 0.0f;                                                   \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        _Pragma("unroll 2")                                                                                            \
        for (int k = 0; k < BK; ++k) {                                                                                 \
            const float4 pv = *(const float4 *) (&smP[k][qr0]);                                                        \
            const float4 vv = *(const float4 *) (&smV[k][tc * 4]);                                                     \
            OQ[0].x = fmaf(pv.x, vv.x, OQ[0].x); OQ[0].y = fmaf(pv.x, vv.y, OQ[0].y);                                  \
            OQ[0].z = fmaf(pv.x, vv.z, OQ[0].z); OQ[0].w = fmaf(pv.x, vv.w, OQ[0].w);                                  \
            OQ[1].x = fmaf(pv.y, vv.x, OQ[1].x); OQ[1].y = fmaf(pv.y, vv.y, OQ[1].y);                                  \
            OQ[1].z = fmaf(pv.y, vv.z, OQ[1].z); OQ[1].w = fmaf(pv.y, vv.w, OQ[1].w);                                  \
            OQ[2].x = fmaf(pv.z, vv.x, OQ[2].x); OQ[2].y = fmaf(pv.z, vv.y, OQ[2].y);                                  \
            OQ[2].z = fmaf(pv.z, vv.z, OQ[2].z); OQ[2].w = fmaf(pv.z, vv.w, OQ[2].w);                                  \
            OQ[3].x = fmaf(pv.w, vv.x, OQ[3].x); OQ[3].y = fmaf(pv.w, vv.y, OQ[3].y);                                  \
            OQ[3].z = fmaf(pv.w, vv.z, OQ[3].z); OQ[3].w = fmaf(pv.w, vv.w, OQ[3].w);                                  \
        }                                                                                                              \
        __syncthreads();                                                                                               \
    }
        NC_ATTN_PV_Q(0, oq0);
        NC_ATTN_PV_Q(64, oq1);
        NC_ATTN_PV_Q(128, oq2);
        NC_ATTN_PV_Q(192, oq3);
#undef NC_ATTN_PV_Q
    }

    if (tok_live) {
        const int h0 = (tr & 3) * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float inv = lsum[r] > 0.0f ? (1.0f / lsum[r]) : 0.0f;
            float4 * dst4 = (float4 *) (out + ((size_t) my_t * H + h0 + r) * D);
            dst4[0 * 16 + tc] = make_float4(oq0[r].x * inv, oq0[r].y * inv, oq0[r].z * inv, oq0[r].w * inv);
            dst4[1 * 16 + tc] = make_float4(oq1[r].x * inv, oq1[r].y * inv, oq1[r].z * inv, oq1[r].w * inv);
            dst4[2 * 16 + tc] = make_float4(oq2[r].x * inv, oq2[r].y * inv, oq2[r].z * inv, oq2[r].w * inv);
            dst4[3 * 16 + tc] = make_float4(oq3[r].x * inv, oq3[r].y * inv, oq3[r].z * inv, oq3[r].w * inv);
        }
    }
}

// k_attn_flash_rdna2 for a sparse step (keep given): the tiles are of the keys the block's 4 tokens keep (their
// union, in order) instead of every key up to the last token's - the same products in other tiles (top-k of 2048 of
// a long context: a fraction of the keys)
__global__ void __launch_bounds__(256, 2) k_attn_flash_rdna2_sparse(const float * __restrict__ q, int T,
                                                          const int8_t * __restrict__ K, const float * __restrict__ ks,
                                                          const int8_t * __restrict__ V, const float * __restrict__ vs,
                                                          int n0, float scale, const uint8_t * __restrict__ keep,
                                                          int ldk, float * __restrict__ out) {
    constexpr int BT = 4, H = 16, BK = 64, D = 256;
    __shared__ float smA[64][64];  // 16 KiB: smQ[32][64] + smK[32][64] during QK; smP[64][64] during PV
    __shared__ float smB[64][64];  // 16 KiB: smV[64][64] during PV
    constexpr int RING = 512;
    __shared__ int ring[RING];     // the kept keys waiting for a tile (at most 63 + 256 + 64 at once)
    __shared__ int fcnt[8];

    float (*smQ)[64] = (float (*)[64]) (&smA[0][0]);
    float (*smK)[64] = (float (*)[64]) (&smA[32][0]);
    float (*smP)[64] = smA;
    float (*smV)[64] = smB;

    const int tid = threadIdx.x;
    const int tr = tid >> 4;  // 0..15 (4 query rows: qr0 = tr * 4)
    const int tc = tid & 15;  // 0..15 (4 keys in QK, 4 dims per quarter in PV)
    const int qr0 = tr * 4;
    const int my_tt = tr >> 2;
    const int t0 = blockIdx.x * BT;
    const int my_t = t0 + my_tt;
    const int jlast = n0 + min(T, t0 + BT) - 1;
    const bool tok_live = my_t < T;
    const int jmine = n0 + my_t;

    float4 oq0[4] = {}, oq1[4] = {}, oq2[4] = {}, oq3[4] = {};
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float lsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int lq_r = tid >> 2;
    const int lq_c = tid & 3;
    const int lq_d = lq_c * 8;
    const int lq_r_sw = lq_r ^ (lq_c << 2);
    const int lqt = t0 + (lq_r >> 4), lqh = lq_r & 15;
    const float * q_row_ptr = (lqt < T) ? (q + ((size_t) lqt * H + lqh) * D + lq_d) : nullptr;
    const int lv_d = lq_c * 16;

    // the keys any of the 4 tokens keeps, in order, 64 a tile (head, tail, pos: the same in every thread)
    int head = 0, tail = 0, pos = 0;
    for (;;) {
        while (tail - head < BK && pos <= jlast) {
            const int j = pos + tid;
            bool any = false;
            if (j <= jlast) {
#pragma unroll
                for (int tt = 0; tt < BT; ++tt) {
                    const int t = t0 + tt;
                    any = any || (t < T && j <= n0 + t && keep[(size_t) t * ldk + j]);
                }
            }
            const unsigned long long bal = __ballot(any);
            const int fw = tid >> 5, fl = tid & 31;
            if (fl == 0) fcnt[fw] = __popcll(bal);
            __syncthreads();
            int off = 0, tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int c = fcnt[w];
                off += w < fw ? c : 0;
                tot += c;
            }
            if (any) {
                ring[(tail + off + __popcll(bal & ((1ull << fl) - 1ull))) & (RING - 1)] = j;
            }
            tail += tot;
            pos += 256;
            __syncthreads();
        }
        const int nt = min(BK, tail - head);
        if (nt <= 0) break;

        // Stage 1: S[64][64] = Q @ K^T via 4x4 micro-tile + float4 ds_read_b128
        float4 s[4] = {};
        const int gj = lq_r < nt ? ring[(head + lq_r) & (RING - 1)] : -1;
#pragma unroll 1
        for (int kk = 0; kk < D; kk += 32) {
            if (q_row_ptr) {
                const float4 q0 = *(const float4 *) (q_row_ptr + kk);
                const float4 q1 = *(const float4 *) (q_row_ptr + kk + 4);
                smQ[lq_d + 0][lq_r_sw] = q0.x; smQ[lq_d + 1][lq_r_sw] = q0.y;
                smQ[lq_d + 2][lq_r_sw] = q0.z; smQ[lq_d + 3][lq_r_sw] = q0.w;
                smQ[lq_d + 4][lq_r_sw] = q1.x; smQ[lq_d + 5][lq_r_sw] = q1.y;
                smQ[lq_d + 6][lq_r_sw] = q1.z; smQ[lq_d + 7][lq_r_sw] = q1.w;
            } else {
                for (int u = 0; u < 8; ++u) smQ[lq_d + u][lq_r_sw] = 0.0f;
            }
            if (gj >= 0) {
                const int2 kv = *(const int2 *) (K + (size_t) gj * D + kk + lq_d);
                const int8_t * kb = (const int8_t *) &kv;
#pragma unroll
                for (int u = 0; u < 8; ++u) smK[lq_d + u][lq_r_sw] = (float) kb[u];
            } else {
                for (int u = 0; u < 8; ++u) smK[lq_d + u][lq_r_sw] = 0.0f;
            }
            __syncthreads();
#pragma unroll 2
            for (int d = 0; d < 32; ++d) {
                const int sw = ((d >> 3) & 3) << 2;
                const float4 qv = *(const float4 *) (&smQ[d][qr0 ^ sw]);
                const float4 kv = *(const float4 *) (&smK[d][(tc * 4) ^ sw]);
                s[0].x = fmaf(qv.x, kv.x, s[0].x); s[0].y = fmaf(qv.x, kv.y, s[0].y);
                s[0].z = fmaf(qv.x, kv.z, s[0].z); s[0].w = fmaf(qv.x, kv.w, s[0].w);
                s[1].x = fmaf(qv.y, kv.x, s[1].x); s[1].y = fmaf(qv.y, kv.y, s[1].y);
                s[1].z = fmaf(qv.y, kv.z, s[1].z); s[1].w = fmaf(qv.y, kv.w, s[1].w);
                s[2].x = fmaf(qv.z, kv.x, s[2].x); s[2].y = fmaf(qv.z, kv.y, s[2].y);
                s[2].z = fmaf(qv.z, kv.z, s[2].z); s[2].w = fmaf(qv.z, kv.w, s[2].w);
                s[3].x = fmaf(qv.w, kv.x, s[3].x); s[3].y = fmaf(qv.w, kv.y, s[3].y);
                s[3].z = fmaf(qv.w, kv.z, s[3].z); s[3].w = fmaf(qv.w, kv.w, s[3].w);
            }
            __syncthreads();
        }

        // Stage 1.5: Online FP32 softmax across 16 sub-warp lanes x 4 keys = 64 keys (zero LDS barriers)
        int kj[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kj[i] = tc * 4 + i < nt ? ring[(head + tc * 4 + i) & (RING - 1)] : -1;
        }
        const float sc0 = kj[0] >= 0 ? ks[kj[0]] * scale : 0.0f;
        const float sc1 = kj[1] >= 0 ? ks[kj[1]] * scale : 0.0f;
        const float sc2 = kj[2] >= 0 ? ks[kj[2]] * scale : 0.0f;
        const float sc3 = kj[3] >= 0 ? ks[kj[3]] * scale : 0.0f;
        uint32_t lv_mask = 0;
        if (tok_live) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (kj[i] >= 0 && kj[i] <= jmine && keep[(size_t) my_t * ldk + kj[i]]) lv_mask |= 1u << i;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float v0 = (lv_mask & 1u) ? s[r].x * sc0 : -INFINITY;
            const float v1 = (lv_mask & 2u) ? s[r].y * sc1 : -INFINITY;
            const float v2 = (lv_mask & 4u) ? s[r].z * sc2 : -INFINITY;
            const float v3 = (lv_mask & 8u) ? s[r].w * sc3 : -INFINITY;
            float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
            for (int x = 8; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 16));
            const float mn = fmaxf(m[r], mx);
            const float p0 = (mn == -INFINITY) ? 0.0f : expf(v0 - mn);
            const float p1 = (mn == -INFINITY) ? 0.0f : expf(v1 - mn);
            const float p2 = (mn == -INFINITY) ? 0.0f : expf(v2 - mn);
            const float p3 = (mn == -INFINITY) ? 0.0f : expf(v3 - mn);
            const float alpha = (mn == -INFINITY) ? 1.0f : expf(m[r] - mn);
            float ps = (p0 + p1) + (p2 + p3);
#pragma unroll
            for (int x = 8; x > 0; x >>= 1) ps += __shfl_xor(ps, x, 16);
            lsum[r] = lsum[r] * alpha + ps;
            m[r] = mn;
            oq0[r].x *= alpha; oq0[r].y *= alpha; oq0[r].z *= alpha; oq0[r].w *= alpha;
            oq1[r].x *= alpha; oq1[r].y *= alpha; oq1[r].z *= alpha; oq1[r].w *= alpha;
            oq2[r].x *= alpha; oq2[r].y *= alpha; oq2[r].z *= alpha; oq2[r].w *= alpha;
            oq3[r].x *= alpha; oq3[r].y *= alpha; oq3[r].z *= alpha; oq3[r].w *= alpha;
            smP[tc * 4 + 0][qr0 + r] = p0;
            smP[tc * 4 + 1][qr0 + r] = p1;
            smP[tc * 4 + 2][qr0 + r] = p2;
            smP[tc * 4 + 3][qr0 + r] = p3;
        }

        // Stage 2: O += P @ V in 4 quarters of 64 dims via 4x4 micro-tile + float4 ds_read_b128
        const float vs_j = (gj >= 0) ? vs[gj] : 0.0f;
#define NC_ATTN_PV_Q(OFF, OQ)                                                                                          \
    {                                                                                                                  \
        if (gj >= 0) {                                                                                             \
            const int4 vq = *(const int4 *) (V + (size_t) gj * D + (OFF) + lv_d);                                      \
            const int8_t * vb = (const int8_t *) &vq;                                                                  \
            for (int u = 0; u < 16; ++u) smV[lq_r][lv_d + u] = (float) vb[u] * vs_j;                                   \
        } else {                                                                                                       \
            for (int u = 0; u < 16; ++u) smV[lq_r][lv_d + u] = 0.0f;                                                   \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        _Pragma("unroll 2")                                                                                            \
        for (int k = 0; k < BK; ++k) {                                                                                 \
            const float4 pv = *(const float4 *) (&smP[k][qr0]);                                                        \
            const float4 vv = *(const float4 *) (&smV[k][tc * 4]);                                                     \
            OQ[0].x = fmaf(pv.x, vv.x, OQ[0].x); OQ[0].y = fmaf(pv.x, vv.y, OQ[0].y);                                  \
            OQ[0].z = fmaf(pv.x, vv.z, OQ[0].z); OQ[0].w = fmaf(pv.x, vv.w, OQ[0].w);                                  \
            OQ[1].x = fmaf(pv.y, vv.x, OQ[1].x); OQ[1].y = fmaf(pv.y, vv.y, OQ[1].y);                                  \
            OQ[1].z = fmaf(pv.y, vv.z, OQ[1].z); OQ[1].w = fmaf(pv.y, vv.w, OQ[1].w);                                  \
            OQ[2].x = fmaf(pv.z, vv.x, OQ[2].x); OQ[2].y = fmaf(pv.z, vv.y, OQ[2].y);                                  \
            OQ[2].z = fmaf(pv.z, vv.z, OQ[2].z); OQ[2].w = fmaf(pv.z, vv.w, OQ[2].w);                                  \
            OQ[3].x = fmaf(pv.w, vv.x, OQ[3].x); OQ[3].y = fmaf(pv.w, vv.y, OQ[3].y);                                  \
            OQ[3].z = fmaf(pv.w, vv.z, OQ[3].z); OQ[3].w = fmaf(pv.w, vv.w, OQ[3].w);                                  \
        }                                                                                                              \
        __syncthreads();                                                                                               \
    }
        NC_ATTN_PV_Q(0, oq0);
        NC_ATTN_PV_Q(64, oq1);
        NC_ATTN_PV_Q(128, oq2);
        NC_ATTN_PV_Q(192, oq3);
#undef NC_ATTN_PV_Q
        head += nt;
    }

    if (tok_live) {
        const int h0 = (tr & 3) * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float inv = lsum[r] > 0.0f ? (1.0f / lsum[r]) : 0.0f;
            float4 * dst4 = (float4 *) (out + ((size_t) my_t * H + h0 + r) * D);
            dst4[0 * 16 + tc] = make_float4(oq0[r].x * inv, oq0[r].y * inv, oq0[r].z * inv, oq0[r].w * inv);
            dst4[1 * 16 + tc] = make_float4(oq1[r].x * inv, oq1[r].y * inv, oq1[r].z * inv, oq1[r].w * inv);
            dst4[2 * 16 + tc] = make_float4(oq2[r].x * inv, oq2[r].y * inv, oq2[r].z * inv, oq2[r].w * inv);
            dst4[3 * 16 + tc] = make_float4(oq3[r].x * inv, oq3[r].y * inv, oq3[r].z * inv, oq3[r].w * inv);
        }
    }
}

// k_attn_flash_rdna2_sparse from topk_mask's lists (idx [T][ldi] in key order, cnt[t] of them) instead of its mask:
// the 4 tokens' keys merged into the same tiles in the same order (the same products), without a pass over every key
// of the context a block (and the lists of 2048 tokens at a time, not the mask rows the score buffer holds)
__device__ __forceinline__ int nc_lb64(const int * a, int v) {  // a[0..63] ascending: how many are < v
    int lo = 0;
#pragma unroll
    for (int s = 32; s > 0; s >>= 1) {
        lo += a[lo + s - 1] < v ? s : 0;
    }
    return lo + (a[lo] < v ? 1 : 0);
}
__global__ void __launch_bounds__(256, 2) k_attn_flash_rdna2_list(const float * __restrict__ q, int T,
                                                          const int8_t * __restrict__ K, const float * __restrict__ ks,
                                                          const int8_t * __restrict__ V, const float * __restrict__ vs,
                                                          int n0, float scale, const int32_t * __restrict__ idx,
                                                          const int32_t * __restrict__ cnt, int ldi,
                                                          float * __restrict__ out) {
    constexpr int BT = 4, H = 16, BK = 64, D = 256;
    __shared__ float smA[64][64];  // 16 KiB: smQ[32][64] + smK[32][64] during QK; smP[64][64] during PV
    __shared__ float smB[64][64];  // 16 KiB: smV[64][64] during PV
    constexpr int RING = 512;
    __shared__ int ring[RING];     // the kept keys waiting for a tile (at most 63 + 256 at once): key | tokens << 20
    __shared__ int cand[BT][64];   // the next 64 entries of each token's list (INT_MAX past its end)
    __shared__ int pref[BT][65];   // how many of a list's entries before each are new to the union (the list first)
    __shared__ int wfirst[8];

    float (*smQ)[64] = (float (*)[64]) (&smA[0][0]);
    float (*smK)[64] = (float (*)[64]) (&smA[32][0]);
    float (*smP)[64] = smA;
    float (*smV)[64] = smB;

    const int tid = threadIdx.x;
    const int tr = tid >> 4;  // 0..15 (4 query rows: qr0 = tr * 4)
    const int tc = tid & 15;  // 0..15 (4 keys in QK, 4 dims per quarter in PV)
    const int qr0 = tr * 4;
    const int my_tt = tr >> 2;
    const int t0 = blockIdx.x * BT;
    const int my_t = t0 + my_tt;
    const bool tok_live = my_t < T;
    const int jmine = n0 + my_t;

    float4 oq0[4] = {}, oq1[4] = {}, oq2[4] = {}, oq3[4] = {};
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float lsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int lq_r = tid >> 2;
    const int lq_c = tid & 3;
    const int lq_d = lq_c * 8;
    const int lq_r_sw = lq_r ^ (lq_c << 2);
    const int lqt = t0 + (lq_r >> 4), lqh = lq_r & 15;
    const float * q_row_ptr = (lqt < T) ? (q + ((size_t) lqt * H + lqh) * D + lq_d) : nullptr;
    const int lv_d = lq_c * 16;

    // the keys any of the 4 tokens keeps, in order, 64 a tile: the 4 lists merged, 64 entries of each at a time; the
    // entries up to the least of the 4 lists' last loaded ones are all loaded, so they go in (head, tail, lp: the same
    // in every thread)
    int head = 0, tail = 0;
    int lp0 = 0, lp1 = 0, lp2 = 0, lp3 = 0;
    const int lc0 = t0 + 0 < T ? cnt[t0 + 0] : 0, lc1 = t0 + 1 < T ? cnt[t0 + 1] : 0;
    const int lc2 = t0 + 2 < T ? cnt[t0 + 2] : 0, lc3 = t0 + 3 < T ? cnt[t0 + 3] : 0;
    const int ct = tid >> 6, ci = tid & 63;  // the list and the entry this thread loads
    const int myc = ct == 0 ? lc0 : ct == 1 ? lc1 : ct == 2 ? lc2 : lc3;
    const int32_t * myl = idx + (size_t) min(t0 + ct, T - 1) * ldi;
    for (;;) {
        while (tail - head < BK && (lp0 < lc0 || lp1 < lc1 || lp2 < lc2 || lp3 < lc3)) {
            const int p = (ct == 0 ? lp0 : ct == 1 ? lp1 : ct == 2 ? lp2 : lp3) + ci;
            const int v = p < myc ? myl[p] : 0x7fffffff;
            cand[ct][ci] = v;
            __syncthreads();
            const int bound = min(min(min(cand[0][63], cand[1][63]), min(cand[2][63], cand[3][63])), 0x7ffffffe);
            unsigned msk = 0;
            if (v <= bound) {
#pragma unroll
                for (int tt = 0; tt < BT; ++tt) {
                    const int at = nc_lb64(cand[tt], v);
                    msk |= (tt == ct || (at < 64 && cand[tt][at] == v)) ? 1u << tt : 0u;
                }
            }
            const bool first = msk != 0 && (msk & ((1u << ct) - 1u)) == 0;
            const unsigned long long bal = __ballot(first);
            const int fw = tid >> 5, fl = tid & 31;
            if (fl == 0) wfirst[fw] = __popcll(bal);
            __syncthreads();
            const int pre = __popcll(bal & ((1ull << fl) - 1ull)) + ((fw & 1) ? wfirst[fw - 1] : 0);
            pref[ct][ci] = pre;
            if (ci == 63) pref[ct][64] = pre + (first ? 1 : 0);
            __syncthreads();
            if (first) {
                int rank = 0;
#pragma unroll
                for (int tt = 0; tt < BT; ++tt) {
                    rank += pref[tt][nc_lb64(cand[tt], v)];
                }
                ring[(tail + rank) & (RING - 1)] = v | (int) (msk << 20);
            }
            lp0 += nc_lb64(cand[0], bound + 1);
            lp1 += nc_lb64(cand[1], bound + 1);
            lp2 += nc_lb64(cand[2], bound + 1);
            lp3 += nc_lb64(cand[3], bound + 1);
            tail += (pref[0][64] + pref[1][64]) + (pref[2][64] + pref[3][64]);
            __syncthreads();
        }
        const int nt = min(BK, tail - head);
        if (nt <= 0) break;

        // Stage 1: S[64][64] = Q @ K^T via 4x4 micro-tile + float4 ds_read_b128
        float4 s[4] = {};
        const int gj = lq_r < nt ? (ring[(head + lq_r) & (RING - 1)] & 0xfffff) : -1;
#pragma unroll 1
        for (int kk = 0; kk < D; kk += 32) {
            if (q_row_ptr) {
                const float4 q0 = *(const float4 *) (q_row_ptr + kk);
                const float4 q1 = *(const float4 *) (q_row_ptr + kk + 4);
                smQ[lq_d + 0][lq_r_sw] = q0.x; smQ[lq_d + 1][lq_r_sw] = q0.y;
                smQ[lq_d + 2][lq_r_sw] = q0.z; smQ[lq_d + 3][lq_r_sw] = q0.w;
                smQ[lq_d + 4][lq_r_sw] = q1.x; smQ[lq_d + 5][lq_r_sw] = q1.y;
                smQ[lq_d + 6][lq_r_sw] = q1.z; smQ[lq_d + 7][lq_r_sw] = q1.w;
            } else {
                for (int u = 0; u < 8; ++u) smQ[lq_d + u][lq_r_sw] = 0.0f;
            }
            if (gj >= 0) {
                const int2 kv = *(const int2 *) (K + (size_t) gj * D + kk + lq_d);
                const int8_t * kb = (const int8_t *) &kv;
#pragma unroll
                for (int u = 0; u < 8; ++u) smK[lq_d + u][lq_r_sw] = (float) kb[u];
            } else {
                for (int u = 0; u < 8; ++u) smK[lq_d + u][lq_r_sw] = 0.0f;
            }
            __syncthreads();
#pragma unroll 2
            for (int d = 0; d < 32; ++d) {
                const int sw = ((d >> 3) & 3) << 2;
                const float4 qv = *(const float4 *) (&smQ[d][qr0 ^ sw]);
                const float4 kv = *(const float4 *) (&smK[d][(tc * 4) ^ sw]);
                s[0].x = fmaf(qv.x, kv.x, s[0].x); s[0].y = fmaf(qv.x, kv.y, s[0].y);
                s[0].z = fmaf(qv.x, kv.z, s[0].z); s[0].w = fmaf(qv.x, kv.w, s[0].w);
                s[1].x = fmaf(qv.y, kv.x, s[1].x); s[1].y = fmaf(qv.y, kv.y, s[1].y);
                s[1].z = fmaf(qv.y, kv.z, s[1].z); s[1].w = fmaf(qv.y, kv.w, s[1].w);
                s[2].x = fmaf(qv.z, kv.x, s[2].x); s[2].y = fmaf(qv.z, kv.y, s[2].y);
                s[2].z = fmaf(qv.z, kv.z, s[2].z); s[2].w = fmaf(qv.z, kv.w, s[2].w);
                s[3].x = fmaf(qv.w, kv.x, s[3].x); s[3].y = fmaf(qv.w, kv.y, s[3].y);
                s[3].z = fmaf(qv.w, kv.z, s[3].z); s[3].w = fmaf(qv.w, kv.w, s[3].w);
            }
            __syncthreads();
        }

        // Stage 1.5: Online FP32 softmax across 16 sub-warp lanes x 4 keys = 64 keys (zero LDS barriers)
        int kj[4], km[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tc * 4 + i < nt ? ring[(head + tc * 4 + i) & (RING - 1)] : -1;
            kj[i] = e >= 0 ? (e & 0xfffff) : -1;
            km[i] = e >= 0 ? (e >> 20) : 0;
        }
        const float sc0 = kj[0] >= 0 ? ks[kj[0]] * scale : 0.0f;
        const float sc1 = kj[1] >= 0 ? ks[kj[1]] * scale : 0.0f;
        const float sc2 = kj[2] >= 0 ? ks[kj[2]] * scale : 0.0f;
        const float sc3 = kj[3] >= 0 ? ks[kj[3]] * scale : 0.0f;
        uint32_t lv_mask = 0;
        if (tok_live) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (kj[i] >= 0 && kj[i] <= jmine && ((km[i] >> my_tt) & 1)) lv_mask |= 1u << i;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float v0 = (lv_mask & 1u) ? s[r].x * sc0 : -INFINITY;
            const float v1 = (lv_mask & 2u) ? s[r].y * sc1 : -INFINITY;
            const float v2 = (lv_mask & 4u) ? s[r].z * sc2 : -INFINITY;
            const float v3 = (lv_mask & 8u) ? s[r].w * sc3 : -INFINITY;
            float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
            for (int x = 8; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 16));
            const float mn = fmaxf(m[r], mx);
            const float p0 = (mn == -INFINITY) ? 0.0f : expf(v0 - mn);
            const float p1 = (mn == -INFINITY) ? 0.0f : expf(v1 - mn);
            const float p2 = (mn == -INFINITY) ? 0.0f : expf(v2 - mn);
            const float p3 = (mn == -INFINITY) ? 0.0f : expf(v3 - mn);
            const float alpha = (mn == -INFINITY) ? 1.0f : expf(m[r] - mn);
            float ps = (p0 + p1) + (p2 + p3);
#pragma unroll
            for (int x = 8; x > 0; x >>= 1) ps += __shfl_xor(ps, x, 16);
            lsum[r] = lsum[r] * alpha + ps;
            m[r] = mn;
            oq0[r].x *= alpha; oq0[r].y *= alpha; oq0[r].z *= alpha; oq0[r].w *= alpha;
            oq1[r].x *= alpha; oq1[r].y *= alpha; oq1[r].z *= alpha; oq1[r].w *= alpha;
            oq2[r].x *= alpha; oq2[r].y *= alpha; oq2[r].z *= alpha; oq2[r].w *= alpha;
            oq3[r].x *= alpha; oq3[r].y *= alpha; oq3[r].z *= alpha; oq3[r].w *= alpha;
            smP[tc * 4 + 0][qr0 + r] = p0;
            smP[tc * 4 + 1][qr0 + r] = p1;
            smP[tc * 4 + 2][qr0 + r] = p2;
            smP[tc * 4 + 3][qr0 + r] = p3;
        }

        // Stage 2: O += P @ V in 4 quarters of 64 dims via 4x4 micro-tile + float4 ds_read_b128
        const float vs_j = (gj >= 0) ? vs[gj] : 0.0f;
#define NC_ATTN_PV_Q(OFF, OQ)                                                                                          \
    {                                                                                                                  \
        if (gj >= 0) {                                                                                             \
            const int4 vq = *(const int4 *) (V + (size_t) gj * D + (OFF) + lv_d);                                      \
            const int8_t * vb = (const int8_t *) &vq;                                                                  \
            for (int u = 0; u < 16; ++u) smV[lq_r][lv_d + u] = (float) vb[u] * vs_j;                                   \
        } else {                                                                                                       \
            for (int u = 0; u < 16; ++u) smV[lq_r][lv_d + u] = 0.0f;                                                   \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        _Pragma("unroll 2")                                                                                            \
        for (int k = 0; k < BK; ++k) {                                                                                 \
            const float4 pv = *(const float4 *) (&smP[k][qr0]);                                                        \
            const float4 vv = *(const float4 *) (&smV[k][tc * 4]);                                                     \
            OQ[0].x = fmaf(pv.x, vv.x, OQ[0].x); OQ[0].y = fmaf(pv.x, vv.y, OQ[0].y);                                  \
            OQ[0].z = fmaf(pv.x, vv.z, OQ[0].z); OQ[0].w = fmaf(pv.x, vv.w, OQ[0].w);                                  \
            OQ[1].x = fmaf(pv.y, vv.x, OQ[1].x); OQ[1].y = fmaf(pv.y, vv.y, OQ[1].y);                                  \
            OQ[1].z = fmaf(pv.y, vv.z, OQ[1].z); OQ[1].w = fmaf(pv.y, vv.w, OQ[1].w);                                  \
            OQ[2].x = fmaf(pv.z, vv.x, OQ[2].x); OQ[2].y = fmaf(pv.z, vv.y, OQ[2].y);                                  \
            OQ[2].z = fmaf(pv.z, vv.z, OQ[2].z); OQ[2].w = fmaf(pv.z, vv.w, OQ[2].w);                                  \
            OQ[3].x = fmaf(pv.w, vv.x, OQ[3].x); OQ[3].y = fmaf(pv.w, vv.y, OQ[3].y);                                  \
            OQ[3].z = fmaf(pv.w, vv.z, OQ[3].z); OQ[3].w = fmaf(pv.w, vv.w, OQ[3].w);                                  \
        }                                                                                                              \
        __syncthreads();                                                                                               \
    }
        NC_ATTN_PV_Q(0, oq0);
        NC_ATTN_PV_Q(64, oq1);
        NC_ATTN_PV_Q(128, oq2);
        NC_ATTN_PV_Q(192, oq3);
#undef NC_ATTN_PV_Q
        head += nt;
    }

    if (tok_live) {
        const int h0 = (tr & 3) * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float inv = lsum[r] > 0.0f ? (1.0f / lsum[r]) : 0.0f;
            float4 * dst4 = (float4 *) (out + ((size_t) my_t * H + h0 + r) * D);
            dst4[0 * 16 + tc] = make_float4(oq0[r].x * inv, oq0[r].y * inv, oq0[r].z * inv, oq0[r].w * inv);
            dst4[1 * 16 + tc] = make_float4(oq1[r].x * inv, oq1[r].y * inv, oq1[r].z * inv, oq1[r].w * inv);
            dst4[2 * 16 + tc] = make_float4(oq2[r].x * inv, oq2[r].y * inv, oq2[r].z * inv, oq2[r].w * inv);
            dst4[3 * 16 + tc] = make_float4(oq3[r].x * inv, oq3[r].y * inv, oq3[r].z * inv, oq3[r].w * inv);
        }
    }
}

bool attn_flash(void * st, const float * q, int T, int H, int D, const int8_t * K, const float * ks, const int8_t * V,
                const float * vs, int n0, float scale, const uint8_t * keep, int ldk, float * out) {
    static const bool off = std::getenv("NC_FLASH") && std::atoi(std::getenv("NC_FLASH")) == 0;
    static const bool has_gfx11_wmma = []() {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            return false;
        }
        const std::string arch(prop.gcnArchName);
        return arch.rfind("gfx1100", 0) == 0 || arch.rfind("gfx1101", 0) == 0 ||
               arch.rfind("gfx1102", 0) == 0 || arch.rfind("gfx1103", 0) == 0;
    }();
    if (off || H != FL_H || D != FL_D) {
        return false;
    }
    if (has_gfx11_wmma) {
        NC_LAUNCH(k_attn_flash, dim3((T + FL_W - 1) / FL_W), dim3(128), q, T, K, ks, V, vs, n0, scale, keep, ldk, out);
        return true;
    }
    static const bool sparse_ok = !std::getenv("NC_FLASH_SPARSE") || std::atoi(std::getenv("NC_FLASH_SPARSE")) != 0;
    if (T >= 16 && keep && sparse_ok) {
        NC_LAUNCH(k_attn_flash_rdna2_sparse, dim3((T + 3) / 4), dim3(256), q, T, K, ks, V, vs, n0, scale, keep, ldk,
                  out);
        return true;
    }
    if (T >= 16) {
        NC_LAUNCH(k_attn_flash_rdna2, dim3((T + 3) / 4), dim3(256), q, T, K, ks, V, vs, n0, scale, keep, ldk, out);
        return true;
    }
    return false;
}
// (NC_SLOT_CHECK) *bad grows when a[0..n) and b[0..n) differ anywhere
__global__ void k_dbg_cmp(const uint8_t * a, const uint8_t * b, uint64_t n, uint32_t * bad) {
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t) gridDim.x * blockDim.x) {
        if (a[i] != b[i]) {
            atomicAdd(bad, 1u);
            return;
        }
    }
}
void dbg_cmp(void * st, const void * a, const void * b, uint64_t n, uint32_t * bad) {
    NC_LAUNCH(k_dbg_cmp, dim3(64), dim3(256), (const uint8_t *) a, (const uint8_t *) b, n, bad);
}
bool attn_flash_list_ok(int H, int D) {
    static const bool off = (std::getenv("NC_FLASH") && std::atoi(std::getenv("NC_FLASH")) == 0) ||
                            (std::getenv("NC_FLASH_SPARSE") && std::atoi(std::getenv("NC_FLASH_SPARSE")) == 0);
    static const bool rdna2 = []() {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            return false;
        }
        const std::string arch(prop.gcnArchName);
        return arch.rfind("gfx1100", 0) != 0 && arch.rfind("gfx1101", 0) != 0 && arch.rfind("gfx1102", 0) != 0 &&
               arch.rfind("gfx1103", 0) != 0;
    }();
    return !off && rdna2 && H == FL_H && D == FL_D;
}
void attn_flash_list(void * st, const float * q, int T, const int8_t * K, const float * ks, const int8_t * V,
                     const float * vs, int n0, float scale, const int32_t * idx, const int32_t * cnt, int ldi,
                     float * out) {
    NC_LAUNCH(k_attn_flash_rdna2_list, dim3((T + 3) / 4), dim3(256), q, T, K, ks, V, vs, n0, scale, idx, cnt, ldi,
              out);
}
void attn_qk(void * st, const float * q, int T, int G, int Dm, const int8_t * K, const float * ks, int n0, float * sc,
             int ldsc, const int32_t * dpos, int n_cap) {
    if (G > 16 || G * Dm > 4096 || Dm % 4 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_qk takes at most 16 heads of 4096 values");
    }
    const int kb = T > 8 ? 128 : 64;  // keys a work-group: fewer at decode, where the keys are all the work
    hipLaunchKernelGGL(k_attn_qk, dim3(blocks(n_cap > 0 ? n_cap : n0 + T, kb), T), dim3(kb), (size_t) G * Dm * 4, (hipStream_t) st, q, G,
                       Dm, K, ks, n0, sc, ldsc, dpos);
    NC_CHECK(hipGetLastError());
}
void attn_qk_idx(void * st, const float * q, int T, int G, int Dm, const int8_t * K, const float * ks,
                 const int32_t * idx, const int32_t * cnt, int ldi, float * sc, int ldsc) {
    if (G > 16 || G * Dm > 4096 || Dm % 4 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_qk takes at most 16 heads of 4096 values");
    }
    static const bool split = !std::getenv("NC_QK_SPLIT") || std::atoi(std::getenv("NC_QK_SPLIT")) != 0;
    if (split && G == 16) {
        hipLaunchKernelGGL(k_attn_qk_idx4, dim3(blocks(ldi, 64), T), dim3(256), (size_t) G * Dm * 4, (hipStream_t) st,
                           q, Dm, K, ks, idx, cnt, ldi, sc, ldsc);
    } else {
        hipLaunchKernelGGL(k_attn_qk_idx, dim3(blocks(ldi, 64), T), dim3(64), (size_t) G * Dm * 4, (hipStream_t) st, q,
                           G, Dm, K, ks, idx, cnt, ldi, sc, ldsc);
    }
    NC_CHECK(hipGetLastError());
}
void attn_softmax_cnt(void * st, float * sc, int T, int H, int ldsc, const int32_t * cnt, float scale) {
    NC_LAUNCH(k_attn_softmax_cnt, dim3(T * H), dim3(256), sc, H, ldsc, cnt, scale);
}
void attn_pv_idx(void * st, const float * p, int T, int H, int ldsc, const int32_t * idx, const int32_t * cnt, int ldi,
                 const int8_t * V, const float * vs, int D, float * out, float * part, int64_t part_floats) {
    if (H > 16 || D > 1024 || D % 32 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_pv takes at most 16 heads");
    }
    // splits of NC_PV_SPL keys (default 32): about 512 work-groups at one input
    static const int spl = std::getenv("NC_PV_SPL") ? std::max(1, std::atoi(std::getenv("NC_PV_SPL"))) : 32;
    int nsp = std::max(1, std::min((512 + T - 1) / T, (ldi + spl - 1) / spl));
    while (nsp > 1 && (int64_t) T * nsp * H * D > part_floats) {
        --nsp;
    }
    const int kspl = (ldi + nsp - 1) / nsp;
    if (nsp == 1) {
        NC_LAUNCH(k_attn_pv_idx, dim3(T, 1), dim3(D), p, H, ldsc, idx, cnt, ldi, V, vs, D, kspl, out);
        return;
    }
    NC_LAUNCH(k_attn_pv_idx, dim3(T, nsp), dim3(D), p, H, ldsc, idx, cnt, ldi, V, vs, D, kspl, part);
    NC_LAUNCH(k_split_sum, dim3(blocks(H * D, 256), T), dim3(256), part, nsp, H * D, out);
}
void attn_softmax(void * st, float * sc, int T, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk,
                  const int32_t * dpos) {
    NC_LAUNCH(k_attn_softmax, dim3(T * H), dim3(256), sc, H, ldsc, n0, scale, keep, ldk, dpos);
}
void attn_pv(void * st, const float * p, int T, int H, int ldsc, int n0, const int8_t * V, const float * vs, int D,
             float * out, float * part, int64_t part_floats, const int32_t * dpos, int n_cap) {
    if (H > 16 || D > 1024 || D % 32 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_pv takes at most 16 heads");
    }
    // the keys split so that about 192 work-groups run (2 a compute unit), splits of 64 keys at least
    const int nmax = n_cap > 0 ? n_cap : n0 + T;
    int nsp = std::max(1, std::min((192 + T - 1) / T, (nmax + 63) / 64));
    while (nsp > 1 && (int64_t) T * nsp * H * D > part_floats) {
        --nsp;
    }
    const int kspl = (nmax + nsp - 1) / nsp;
    if (nsp == 1) {
        NC_LAUNCH(k_attn_pv, dim3(T, 1), dim3(D), p, H, ldsc, n0, V, vs, D, kspl, out, dpos);
        return;
    }
    NC_LAUNCH(k_attn_pv, dim3(T, nsp), dim3(D), p, H, ldsc, n0, V, vs, D, kspl, part, dpos);
    NC_LAUNCH(k_split_sum, dim3(blocks(H * D, 256), T), dim3(256), part, nsp, H * D, out);
}
void idx_score(void * st, const float * q, const float * w, int T, int IH, int ID, const int8_t * ik,
               const float * iks, int n0, float scale, float * sc, int ldsc, const int32_t * dpos, int n_cap) {
    static const bool tiled = !std::getenv("NC_IDX_TILED") || std::atoi(std::getenv("NC_IDX_TILED")) != 0;
    if (tiled && dpos == nullptr && T >= 16 && IH == 4 && ID == 128) {
        const int n_kv = n_cap > 0 ? n_cap : n0 + T;
        NC_LAUNCH(k_idx_score_tiled, dim3(blocks(n_kv, 64), blocks(T, 64)), dim3(256), q, w, T, ik, iks, n0, scale, sc,
                  ldsc);
        return;
    }
    static const bool dec = !std::getenv("NC_IDX_DEC") || std::atoi(std::getenv("NC_IDX_DEC")) != 0;
    if (dec && IH == 4 && ID == 128) {
        NC_LAUNCH(k_idx_score_dec, dim3(blocks(n_cap > 0 ? n_cap : n0 + T, 256), T), dim3(256), q, w, ik, iks, n0, scale,
                  sc, ldsc, dpos);
        return;
    }
    hipLaunchKernelGGL(k_idx_score, dim3(blocks(n_cap > 0 ? n_cap : n0 + T, 128), T), dim3(128), (size_t) IH * ID * 4, (hipStream_t) st,
                       q, w, IH, ID, ik, iks, n0, scale, sc, ldsc, dpos);
    NC_CHECK(hipGetLastError());
}
void quant_rows(void * st, const float * x, int T, int n, int8_t * q, float * s, int n0, const int32_t * dpos) {
    NC_LAUNCH(k_quant_rows, dim3(T), dim3(128), x, n, q, s, n0, dpos);
}
void topk_mask(void * st, const float * sc, int T, int ldsc, int n0, int K, uint8_t * keep, int ldk,
               const int32_t * dpos, int32_t * idx, int32_t * cnt, int ldi) {
    static const bool list = !std::getenv("NC_TOPK_LIST") || std::atoi(std::getenv("NC_TOPK_LIST")) != 0;
    if (list && keep == nullptr && idx != nullptr) {
        NC_LAUNCH(k_topk_list, dim3(T), dim3(1024), sc, ldsc, n0, K, dpos, idx, cnt, ldi);
        return;
    }
    NC_LAUNCH(k_topk_mask, dim3(T), dim3(1024), sc, ldsc, n0, K, keep, ldk, dpos, idx, cnt, ldi);
}
void gather_rows(void * st, const float * x, const int32_t * rows, int n_rows, int n, float * g) {
    if (n_rows > 0) {
        NC_LAUNCH(k_gather_rows, dim3(n_rows), dim3(256), x, rows, n, g);
    }
}
void combine_rows(void * st, const float * o, const int32_t * pos, const float * w, int T, int k_, int n, float * y) {
    NC_LAUNCH(k_combine_rows, dim3(T), dim3(256), o, pos, w, k_, n, y);
}

void route_topk(void * st, const float * logits, int T, int NE, int NU, const float * bias, bool bias_on_logits,
                bool norm, float scale, int32_t * sel, float * wts) {
    if (NE > 1024 || NU > 64) {
        throw std::runtime_error("nemochonk gpu: route_topk takes at most 1024 experts, 64 used");
    }
    if (NE <= 512) {
        NC_LAUNCH(k_route_topk_w32, dim3(T), dim3(32), logits, NE, NU, bias, (int) bias_on_logits, (int) norm, scale,
                  sel, wts);
        return;
    }
    NC_LAUNCH(k_route_topk, dim3(T), dim3(256), logits, NE, NU, bias, (int) bias_on_logits, (int) norm, scale, sel,
              wts);
}

bool moe_type_ok(uint32_t type) {
    switch (type) {
#define NC_T(T) case q4::T_##T:
        NC_MOE_TYPES(NC_T)
#undef NC_T
        return true;
        default:
            return false;
    }
}

void moe_up(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
            const float * x, int ldx, const int32_t * sel, int T, int NU, float c, float * u, void * codes) {
    if (type == q4::T_MXFP4 && NU <= 16 && n_in % 32 == 0 && ldx % 4 == 0 && !std::getenv("NC_UP1")) {
        static const bool fp32 = std::getenv("NC_MXFP4_FP32") && std::atoi(std::getenv("NC_MXFP4_FP32")) != 0;
        if (!fp32 && codes && ldx == n_in) {
            const size_t xq_bytes = (((size_t) T * n_in + 15u) & ~15u);
            int8_t * xq = (int8_t *) codes;
            float * xd = (float *) ((uint8_t *) codes + xq_bytes);
            NC_LAUNCH(k_quant_q8_only, dim3((T * (n_in / 32) + 7) / 8), dim3(256), x, T * n_in, xq, xd);
            hipLaunchKernelGGL(k_up_mxfp4_i8<4>, dim3((unsigned) ((n_out + 3) / 4), (unsigned) T), dim3(32 * NU), 0,
                               (hipStream_t) st, tab, n_in, n_out, xq, xd, sel, NU, c, u);
            NC_CHECK(hipGetLastError());
            return;
        }
        hipLaunchKernelGGL(k_up_mxfp4<4>, dim3((unsigned) ((n_out + 3) / 4), (unsigned) T), dim3(32 * NU), 0,
                           (hipStream_t) st, tab, n_in, n_out, x, ldx, sel, NU, c, u);
        NC_CHECK(hipGetLastError());
        return;
    }
    if (type == q4::T_Q3_K && NU <= 16 && n_in % 256 == 0 && n_out % 2 == 0 && !std::getenv("NC_UP1")) {
        hipLaunchKernelGGL(k_up_q3k3<2>, dim3((unsigned) (n_out / 2), (unsigned) T), dim3(32 * NU), 0,
                           (hipStream_t) st, tab, n_in, n_out, x, ldx, sel, NU, c, u);
        NC_CHECK(hipGetLastError());
        return;
    }
    (void) rb;
    if (n_in <= 2048 && !std::getenv("NC_UP1")) {
        constexpr int RPW = 4;
        const int rows = 8 * RPW;
        const dim3 grid((unsigned) ((n_out + rows - 1) / rows), (unsigned) (T * NU));
        const size_t lds = (size_t) n_in * 4 + (size_t) rows * rb + 16;
        switch (type) {
#define NC_T(TY)                                                                                                    \
    case q4::T_##TY:                                                                                                \
        hipLaunchKernelGGL((k_moe_up2<q4::T_##TY, RPW>), grid, dim3(256), lds, (hipStream_t) st, tab, rb, n_in,     \
                           n_out, x, ldx, sel, NU, c, u);                                                           \
        break;
            NC_MOE_TYPES(NC_T)
#undef NC_T
            default:
                throw std::runtime_error("nemochonk gpu: moe_up has no decoder for type " + std::to_string(type));
        }
        NC_CHECK(hipGetLastError());
        return;
    }
    const int rows = 4;  // waves (rows) a work-group
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), (unsigned) (T * NU));
    const size_t lds = (size_t) n_in * 4 + (size_t) rows * rb + 16;
    switch (type) {
#define NC_T(TY)                                                                                                     \
    case q4::T_##TY:                                                                                                 \
        hipLaunchKernelGGL(k_moe_up<q4::T_##TY>, grid, dim3(rows * 32), lds, (hipStream_t) st, tab, rb, n_in, n_out, \
                           x, ldx, sel, NU, c, u);                                                                   \
        break;
        NC_MOE_TYPES(NC_T)
#undef NC_T
        default:
            throw std::runtime_error("nemochonk gpu: moe_up has no decoder for type " + std::to_string(type));
    }
    NC_CHECK(hipGetLastError());
}

void moe_down(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
              const float * u, const int32_t * sel, const float * wts, int T, int NU, float * y, void * codes) {
    if (type == q4::T_MXFP4 && NU <= 16 && n_in % 32 == 0 && !std::getenv("NC_UP1")) {
        static const bool fp32 = std::getenv("NC_MXFP4_FP32") && std::atoi(std::getenv("NC_MXFP4_FP32")) != 0;
        if (!fp32 && codes) {
            const int n_rows = T * NU;
            const size_t uq_bytes = (((size_t) n_rows * n_in + 15u) & ~15u);
            int8_t * uq = (int8_t *) codes;
            float * ud = (float *) ((uint8_t *) codes + uq_bytes);
            NC_LAUNCH(k_quant_q8_only, dim3((n_rows * (n_in / 32) + 7) / 8), dim3(256), u, n_rows * n_in, uq, ud);
            static const int down_r = std::getenv("NC_DOWN_R") ? std::atoi(std::getenv("NC_DOWN_R")) : 2;
            if (down_r == 4) {
                hipLaunchKernelGGL(k_down_mxfp4_i8<4>, dim3((unsigned) ((n_out + 3) / 4), (unsigned) T), dim3(32 * NU), 0,
                                   (hipStream_t) st, tab, n_in, n_out, uq, ud, sel, wts, NU, y);
            } else {
                hipLaunchKernelGGL(k_down_mxfp4_i8<2>, dim3((unsigned) ((n_out + 1) / 2), (unsigned) T), dim3(32 * NU), 0,
                                   (hipStream_t) st, tab, n_in, n_out, uq, ud, sel, wts, NU, y);
            }
            NC_CHECK(hipGetLastError());
            return;
        }
        hipLaunchKernelGGL(k_down_mxfp4<2>, dim3((unsigned) ((n_out + 1) / 2), (unsigned) T), dim3(32 * NU), 0,
                           (hipStream_t) st, tab, n_in, n_out, u, sel, wts, NU, y);
        NC_CHECK(hipGetLastError());
        return;
    }
    if (type == q4::T_Q4_K && NU <= 16 && n_in % 256 == 0 && !std::getenv("NC_UP1")) {
        hipLaunchKernelGGL(k_down_q4k2<2>, dim3((unsigned) ((n_out + 1) / 2), (unsigned) T), dim3(32 * NU), 0,
                           (hipStream_t) st, tab, n_in, n_out, u, sel, wts, NU, y);
        NC_CHECK(hipGetLastError());
        return;
    }
    const int rows = 4;
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), (unsigned) T);
    const size_t lds = (size_t) n_in * 4 + (size_t) rows * rb + 16;
    switch (type) {
#define NC_T(TY)                                                                                                       \
    case q4::T_##TY:                                                                                                   \
        hipLaunchKernelGGL(k_moe_down<q4::T_##TY>, grid, dim3(rows * 32), lds, (hipStream_t) st, tab, rb, n_in, n_out, \
                           u, sel, wts, NU, y);                                                                        \
        break;
        NC_MOE_TYPES(NC_T)
#undef NC_T
        default:
            throw std::runtime_error("nemochonk gpu: moe_down has no decoder for type " + std::to_string(type));
    }
    NC_CHECK(hipGetLastError());
}

bool moe_down_fast_ok(uint32_t type, uint64_t rb) { return q4g_moevf_supported(type, rb); }
int64_t moe_codes_floats(int n_in, int P) { return q4_xq_row_floats(n_in, P); }

void moe_down_fast(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
                   const float * u, const int32_t * sel, const float * wts, int T, int NU, float * y, float * codes,
                   int P) {
    q4_wdesc w;
    w.type = type;
    w.n_in = n_in;
    w.n_out = n_out;
    w.row_bytes = rb;
    w.experts = tab;
    const int64_t ldq = q4_xq_row_floats(n_in, P);
    q4a_mm q{};
    q.w = w;
    q.x = u;
    q.ldx = n_in;
    q.y = codes;
    q.ldy = (int32_t) ldq;
    q.T = T * NU;
    q4g_quant_fast((hipStream_t) st, q, P);
    q4a_moevf g{};
    g.mm.w = w;
    g.mm.T = T;
    g.sel = sel;
    g.lsel = NU;
    g.k0 = NU;
    g.k_il = NU;
    g.src = codes;
    g.ldq = (int32_t) ldq;
    g.wts = wts;
    g.lwt = NU;
    g.y = y;
    g.ldy = n_out;
    q4g_moevf_down((hipStream_t) st, g, P);
}

std::string pci_id(int device) {
    char b[32] = "-";
    if (hipDeviceGetPCIBusId(b, sizeof b, device) != hipSuccess) {
        (void) hipGetLastError();
        return "-";
    }
    return b;
}

// A decode step's missed experts staged in VRAM: lt = the layer's table, then each pair's expert whose up rows are
// in [hlo, hhi) (the registered host pages: read over the bus) copied into stage slot j (the pair's index; a repeat
// of an earlier pair's expert is left to that one) with wide coalesced reads, and lt pointed at the copy
__global__ void k_ltab_copy(const uint8_t * const * tab, const uint8_t ** lt, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        lt[i] = tab[i];
    }
}
// Cached wide 16-byte PCIe host -> VRAM copy (keeps RDNA2 L2 request combining intact, 13 VGPR, zero spills).
__device__ __forceinline__ void stage_copy_vec(nc_gptr_v4w __restrict__ dst, nc_gptr_v4 __restrict__ src, uint64_t n16) {
    const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < n16; w += stride) {
        dst[w] = src[w];
    }
}

__device__ __forceinline__ int stage_miss_slot(const uint8_t * const * __restrict__ tab,
                                               const int32_t * __restrict__ sel, int j, int e, int NE,
                                               const uint8_t * hlo, const uint8_t * hhi, int max_stage) {
    if (e < 0 || e >= NE) {
        return -1;
    }
    const uint8_t * up = tab[e];
    if (up < hlo || up >= hhi) {
        return -1;  // resident in VRAM
    }
    for (int i = 0; i < j; ++i) {
        if (sel[i] == e) {
            return -1;  // already handled by an earlier pair
        }
    }
    int dslot = 0;
    for (int i = 0; i < j; ++i) {
        const int ei = sel[i];
        if (ei < 0 || ei >= NE) {
            continue;
        }
        const uint8_t * ui = tab[ei];
        if (ui >= hlo && ui < hhi) {
            bool dup = false;
            for (int p = 0; p < i; ++p) {
                if (sel[p] == ei) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                ++dslot;
            }
        }
    }
    return dslot < max_stage ? dslot : -1;
}

__global__ void __launch_bounds__(256) k_stage_miss(const uint8_t * const * __restrict__ tab,
                                                    const uint8_t ** __restrict__ lt,
                                                    const int32_t * __restrict__ sel, int NE, const uint8_t * hlo,
                                                    const uint8_t * hhi, uint8_t * __restrict__ stage, uint64_t sb,
                                                    uint64_t up_off, uint64_t ub, uint64_t db, int max_stage) {
    const int j = blockIdx.y;
    const int e = sel[j];
    const int dslot = stage_miss_slot(tab, sel, j, e, NE, hlo, hhi, max_stage);
    if (dslot < 0) {
        return;
    }
    uint8_t * dst = stage + (uint64_t) dslot * sb;
    stage_copy_vec((nc_gptr_v4w) dst, (nc_gptr_v4) tab[e], ub >> 4);
    stage_copy_vec((nc_gptr_v4w) (dst + up_off), (nc_gptr_v4) tab[NE + e], db >> 4);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        lt[e] = dst;
        lt[NE + e] = dst + up_off;
    }
}

// The next MoE layer's router logits for the expert prefetch (a prediction only: never feeds the answer):
// y[t][r] = W[r] . x[t], W F32 [n_out][n_in], one block a row, T <= 8.
__global__ void __launch_bounds__(256) k_router_f32(const float * __restrict__ w, int n_in,
                                                    const float * __restrict__ x, int T, float * __restrict__ y,
                                                    int ldy) {
    const int r = blockIdx.x;
    const float * wr = w + (size_t) r * n_in;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        acc[t] = 0.0f;
    }
    for (int i = threadIdx.x; i < n_in; i += 256) {
        const float wv = wr[i];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                acc[t] += wv * x[(size_t) t * n_in + i];
            }
        }
    }
    __shared__ float red[8][256];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        red[t][threadIdx.x] = acc[t];
    }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                red[t][threadIdx.x] += red[t][threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if ((int) threadIdx.x < T) {
        y[(size_t) threadIdx.x * ldy + r] = red[threadIdx.x][0];
    }
}
void router_f32(void * st, const float * w, int n_in, int n_out, const float * x, int T, float * y, int ldy) {
    NC_LAUNCH(k_router_f32, dim3(n_out), dim3(256), w, n_in, x, T, y, ldy);
}

void stage_misses(void * st, const uint8_t * const * tab, const uint8_t ** lt, const int32_t * sel, int P, int NE,
                  const uint8_t * hlo, const uint8_t * hhi, uint8_t * stage, uint64_t sb, uint64_t up_off, uint64_t ub,
                  uint64_t db, int max_stage) {
    NC_LAUNCH(k_ltab_copy, dim3((2 * NE + 255) / 256), dim3(256), tab, lt, 2 * NE);
    static const int ch = std::getenv("NC_STAGE_CH") ? std::atoi(std::getenv("NC_STAGE_CH")) : 6;
    NC_LAUNCH(k_stage_miss, dim3(ch, P), dim3(256), tab, lt, sel, NE, hlo, hhi, stage, sb, up_off, ub, db, max_stage);
}

bool gemvn(void * st, uint32_t type, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
           int T, float * y, int ldy, void * scratch, bool x_ready, float relu_c, bool add_y) {
    static const bool on = !std::getenv("NC_GEMVN") || std::atoi(std::getenv("NC_GEMVN")) != 0;
    if (!on || T < 2 || T > 8 || n_in > k_x8_max) {
        return false;
    }
    if (type == q4::T_Q8_0) {
        static const bool q8_on = !std::getenv("NC_Q8_FAST") || std::atoi(std::getenv("NC_Q8_FAST")) != 0;
        if (!q8_on || !scratch || n_in % 32 != 0) {
            return false;
        }
        int8_t * xq = (int8_t *) scratch;
        float * xd = (float *) (xq + 8 * k_x8_max);
        if (!x_ready) {
            if (ldx == n_in) {
                NC_LAUNCH(k_quant_q8_only, dim3((T * (n_in / 32) + 7) / 8), dim3(256), x, T * n_in, xq, xd);
            } else {
                for (int j = 0; j < T; ++j) {
                    NC_LAUNCH(k_quant_q8_only, dim3((n_in / 32 + 7) / 8), dim3(256), x + (size_t) j * ldx, n_in,
                              xq + (size_t) j * n_in, xd + (size_t) j * (n_in / 32));
                }
            }
        }
        static const int wg_sm = std::getenv("NC_Q8_WG") ? std::atoi(std::getenv("NC_Q8_WG")) : 128;
        const int wg = n_out <= 8192 ? wg_sm : 256;
        const int nw = wg / 32;
        const int ay = add_y ? 1 : 0;
        if ((n_in >> 5) < 32 && n_out >= 256) {
            constexpr int R = 4;
            const unsigned g = (unsigned) ((n_out + nw * R - 1) / (nw * R));
#define NC_Q8NS(N) hipLaunchKernelGGL((k_gemvn_q8_0_short<R, N>), dim3(g), dim3(wg), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, y, ldy, relu_c, ay)
            switch (T) {
                case 2: NC_Q8NS(2); break;
                case 3: NC_Q8NS(3); break;
                case 4: NC_Q8NS(4); break;
                case 5: NC_Q8NS(5); break;
                case 6: NC_Q8NS(6); break;
                case 7: NC_Q8NS(7); break;
                default: NC_Q8NS(8); break;
            }
#undef NC_Q8NS
            NC_CHECK(hipGetLastError());
            return true;
        }
        const int R = (T <= 4 && n_out >= 256) ? 2 : 1;
        const unsigned g = (unsigned) ((n_out + nw * R - 1) / (nw * R));
#define NC_Q8N(RR, N) hipLaunchKernelGGL((k_gemvn_q8_0<RR, N>), dim3(g), dim3(wg), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, y, ldy, relu_c, ay)
        switch (T) {
            case 2: if (R == 2) NC_Q8N(2, 2); else NC_Q8N(1, 2); break;
            case 3: if (R == 2) NC_Q8N(2, 3); else NC_Q8N(1, 3); break;
            case 4: if (R == 2) NC_Q8N(2, 4); else NC_Q8N(1, 4); break;
            case 5: NC_Q8N(1, 5); break;
            case 6: NC_Q8N(1, 6); break;
            case 7: NC_Q8N(1, 7); break;
            default: NC_Q8N(1, 8); break;
        }
#undef NC_Q8N
        NC_CHECK(hipGetLastError());
        return true;
    }
    if (relu_c != 0.0f || add_y) {
        return false;
    }
    if ((type != q4::T_Q3_K && type != q4::T_Q4_K) || n_in % 256 != 0 ||
        (type == q4::T_Q4_K && ((((uintptr_t) w) | rb) & 15) != 0)) {
        return false;
    }
    int8_t * xq = (int8_t *) scratch;
    float * xd = (float *) (xq + 8 * k_x8_max);
    int * xs = (int *) (xd + 8 * (k_x8_max / 32));
    if (!x_ready) {
        if (ldx == n_in) {
            NC_LAUNCH(k_quant_x8, dim3((T * n_in / 32 + 7) / 8), dim3(256), x, T * n_in, xq, xd, xs);
        } else {
            for (int j = 0; j < T; ++j) {
                NC_LAUNCH(k_quant_x8, dim3((n_in / 32 + 7) / 8), dim3(256), x + (size_t) j * ldx, n_in,
                          xq + (size_t) j * n_in, xd + (size_t) j * (n_in / 32), xs + (size_t) j * (n_in / 16));
            }
        }
    }
    const int R = T <= 4 ? 2 : 1;
    const unsigned g = (unsigned) ((n_out + 8 * R - 1) / (8 * R));
#define NC_IN(Q, RR, N) hipLaunchKernelGGL((k_gemv_i8n<Q, RR, N>), dim3(g), dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, xs, y, ldy)
#define NC_INQ(Q) switch (T) { \
        case 2: if (R == 2) NC_IN(Q, 2, 2); else NC_IN(Q, 1, 2); break; \
        case 3: if (R == 2) NC_IN(Q, 2, 3); else NC_IN(Q, 1, 3); break; \
        case 4: if (R == 2) NC_IN(Q, 2, 4); else NC_IN(Q, 1, 4); break; \
        case 5: NC_IN(Q, 1, 5); break; case 6: NC_IN(Q, 1, 6); break; case 7: NC_IN(Q, 1, 7); break; \
        default: NC_IN(Q, 1, 8); break; }
    if (type == q4::T_Q3_K) {
        NC_INQ(true)
    } else {
        NC_INQ(false)
    }
#undef NC_INQ
#undef NC_IN
    NC_CHECK(hipGetLastError());
    return true;
}
bool gemv1(void * st, uint32_t type, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, float * y,
           void * scratch, bool x_ready, float relu_c, bool add_y) {
    if (type == q4::T_Q8_0) {
        static const bool q8_on = !std::getenv("NC_Q8_FAST") || std::atoi(std::getenv("NC_Q8_FAST")) != 0;
        if (!q8_on || !scratch || n_in % 32 != 0 || n_in > k_x8_max) {
            return false;
        }
        int8_t * xq = (int8_t *) scratch;
        float * xd = (float *) (xq + k_x8_max);
        if (!x_ready) {
            NC_LAUNCH(k_quant_q8_only, dim3((n_in / 32 + 7) / 8), dim3(256), x, n_in, xq, xd);
        }
        static const int wg_sm = std::getenv("NC_Q8_WG") ? std::atoi(std::getenv("NC_Q8_WG")) : 128;
        const int wg = n_out <= 8192 ? wg_sm : 256;
        const int nw = wg / 32;
        const int ay = add_y ? 1 : 0;
        if ((n_in >> 5) < 32 && n_out >= 256) {
            constexpr int rows = 4;
            const unsigned g = (unsigned) ((n_out + nw * rows - 1) / (nw * rows));
            hipLaunchKernelGGL(k_gemv_q8_0_short<rows>, dim3(g), dim3(wg), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, y, relu_c, ay);
            NC_CHECK(hipGetLastError());
            return true;
        }
        static const bool r4 = !std::getenv("NC_Q8_R4") || std::atoi(std::getenv("NC_Q8_R4")) != 0;
        const int rows = (r4 ? n_out >= 3072 : n_out >= 8192) ? 4 : (n_out >= 256 ? 2 : 1);
        const unsigned g = (unsigned) ((n_out + nw * rows - 1) / (nw * rows));
        if (rows == 1) {
            hipLaunchKernelGGL(k_gemv_q8_0<1>, dim3(g), dim3(wg), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, y, relu_c, ay);
        } else if (rows == 2) {
            hipLaunchKernelGGL(k_gemv_q8_0<2>, dim3(g), dim3(wg), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, y, relu_c, ay);
        } else {
            hipLaunchKernelGGL(k_gemv_q8_0<4>, dim3(g), dim3(wg), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, y, relu_c, ay);
        }
        NC_CHECK(hipGetLastError());
        return true;
    }
    if (relu_c != 0.0f || add_y) {
        return false;
    }
    if ((type != q4::T_Q3_K && type != q4::T_Q4_K) || n_in % 256 != 0 || (((uintptr_t) x) & 15) != 0) {
        return false;
    }
    if (type == q4::T_Q4_K && ((((uintptr_t) w) | rb) & 15) != 0) {
        return false;
    }
    static const bool i8 = !std::getenv("NC_I8") || std::atoi(std::getenv("NC_I8")) != 0;
    if (i8 && scratch && n_in <= k_x8_max) {
        int8_t * xq = (int8_t *) scratch;
        float * xd = (float *) (xq + k_x8_max);
        int * xs = (int *) (xd + k_x8_max / 32);
        if (!x_ready) {
            NC_LAUNCH(k_quant_x8, dim3((n_in / 32 + 7) / 8), dim3(256), x, n_in, xq, xd, xs);
        }
        // about 3 items a lane: the rows a wave takes from the items a row has
        const int NI = (n_in / 256) * (type == q4::T_Q3_K ? 4 : 8);
        const int rows = std::max(1, std::min(4, 96 / NI));
        const unsigned g = (unsigned) ((n_out + 8 * rows - 1) / (8 * rows));
#define NC_I8L(Q, R) hipLaunchKernelGGL((k_gemv_i8<Q, R>), dim3(g), dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, xs, y)
        if (type == q4::T_Q3_K) {
            if (rows == 1) NC_I8L(true, 1); else if (rows == 2) NC_I8L(true, 2); else NC_I8L(true, 4);
        } else {
            if (rows == 1) NC_I8L(false, 1); else if (rows == 2) NC_I8L(false, 2); else NC_I8L(false, 4);
        }
#undef NC_I8L
        NC_CHECK(hipGetLastError());
        return true;
    }
    constexpr int ROWS = 2;
    const unsigned grid = (unsigned) ((n_out + 8 * ROWS - 1) / (8 * ROWS));
    if (type == q4::T_Q3_K && n_in <= 8192 && (n_out < 256 || n_out >= 6144)) {
        const int r = n_out < 256 ? 1 : 2;
        const unsigned g = (unsigned) ((n_out + 8 * r - 1) / (8 * r));
        if (r == 1) {
            hipLaunchKernelGGL(k_gemv_q3k<1>, dim3(g), dim3(256), 4 * n_in, (hipStream_t) st, w, rb, n_in, n_out, x, y);
        } else {
            hipLaunchKernelGGL(k_gemv_q3k<2>, dim3(g), dim3(256), 4 * n_in, (hipStream_t) st, w, rb, n_in, n_out, x, y);
        }
        NC_CHECK(hipGetLastError());
        return true;
    }
    if (type == q4::T_Q3_K) {
        hipLaunchKernelGGL((k_gemv1<true, ROWS>), dim3(grid), dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, x, y);
    } else {
        hipLaunchKernelGGL((k_gemv1<false, ROWS>), dim3(grid), dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, x,
                           y);
    }
    NC_CHECK(hipGetLastError());
    return true;
}

bool gemv_q8_pack(void * st, const q8_pack_desc & d, const float * x, int ldx, int T, void * scratch) {
    static const bool on = !std::getenv("NC_Q8_PACK") || std::atoi(std::getenv("NC_Q8_PACK")) != 0;
    if (!on || !scratch || T < 1 || T > 8 || d.n_mats < 2 || d.n_mats > 6 || d.n_in % 32 != 0 || d.n_in > k_x8_max) {
        return false;
    }
    const int tot = d.row_off[d.n_mats];
    int8_t * xq = (int8_t *) scratch;
    float * xd = (float *) (xq + (T == 1 ? k_x8_max : 8 * k_x8_max));
    static const int wg_sm = std::getenv("NC_Q8_WG") ? std::atoi(std::getenv("NC_Q8_WG")) : 128;
    const int wg = tot <= 8192 ? wg_sm : 256;
    const int nw = wg / 32;
    if (T == 1) {
        NC_LAUNCH(k_quant_q8_only, dim3((d.n_in / 32 + 7) / 8), dim3(256), x, d.n_in, xq, xd);
        static const bool r4 = !std::getenv("NC_Q8_R4") || std::atoi(std::getenv("NC_Q8_R4")) != 0;
        if (r4 && tot >= 3072) {
            constexpr int R = 4;
            const unsigned g = (unsigned) ((tot + nw * R - 1) / (nw * R));
            hipLaunchKernelGGL(k_gemv_q8_0_pack<R>, dim3(g), dim3(wg), 0, (hipStream_t) st, d, xq, xd);
        } else {
            constexpr int R = 2;
            const unsigned g = (unsigned) ((tot + nw * R - 1) / (nw * R));
            hipLaunchKernelGGL(k_gemv_q8_0_pack<R>, dim3(g), dim3(wg), 0, (hipStream_t) st, d, xq, xd);
        }
    } else {
        if (ldx == d.n_in) {
            NC_LAUNCH(k_quant_q8_only, dim3((T * (d.n_in / 32) + 7) / 8), dim3(256), x, T * d.n_in, xq, xd);
        } else {
            for (int j = 0; j < T; ++j) {
                NC_LAUNCH(k_quant_q8_only, dim3((d.n_in / 32 + 7) / 8), dim3(256), x + (size_t) j * ldx, d.n_in,
                          xq + (size_t) j * d.n_in, xd + (size_t) j * (d.n_in / 32));
            }
        }
        const int R = T <= 4 ? 2 : 1;
        const unsigned g = (unsigned) ((tot + nw * R - 1) / (nw * R));
#define NC_QP(RR, N) hipLaunchKernelGGL((k_gemvn_q8_0_pack<RR, N>), dim3(g), dim3(wg), 0, (hipStream_t) st, d, xq, xd)
        switch (T) {
            case 2: NC_QP(2, 2); break;
            case 3: NC_QP(2, 3); break;
            case 4: NC_QP(2, 4); break;
            case 5: NC_QP(1, 5); break;
            case 6: NC_QP(1, 6); break;
            case 7: NC_QP(1, 7); break;
            default: NC_QP(1, 8); break;
        }
#undef NC_QP
    }
    NC_CHECK(hipGetLastError());
    return true;
}

bool gemm_q8_0(void * st, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, int ldx, int T,
               float * y, int ldy, void * scratch, uint64_t scratch_bytes, bool x_ready, float relu_c, bool add_y) {
    static const bool on = !std::getenv("NC_PREFILL_CANON") || std::atoi(std::getenv("NC_PREFILL_CANON")) == 0;
    if (!on || !scratch || T <= 8 || n_in % 32 != 0 || n_out <= 0) {
        return false;
    }
    const uint64_t row_q = (uint64_t) n_in + (uint64_t) (n_in / 32) * 4ull;
    const int max_t = (int) ((scratch_bytes > 256 ? (scratch_bytes - 256) : 0) / row_q);
    if (max_t < 64) {
        return false;
    }
    const int ay = add_y ? 1 : 0;
    // (one pass whenever the scratch holds all T rows: the caller may mark them quantized for the next product)
    const int step_t = T <= max_t ? T : (max_t & ~63);
    for (int t0 = 0; t0 < T; t0 += step_t) {
        const int tn = std::min(step_t, T - t0);
        const uint64_t xq_bytes = (((uint64_t) tn * n_in + 63ull) & ~63ull);
        int8_t * xq = (int8_t *) scratch;
        float * xd = (float *) ((uint8_t *) scratch + xq_bytes);
        if (!(x_ready && t0 == 0 && tn == T)) {
            if (ldx == n_in) {
                NC_LAUNCH(k_quant_q8_only, dim3((tn * (n_in / 32) + 7) / 8), dim3(256), x + (size_t) t0 * ldx,
                          tn * n_in, xq, xd);
            } else {
                for (int j = 0; j < tn; ++j) {
                    NC_LAUNCH(k_quant_q8_only, dim3((n_in / 32 + 7) / 8), dim3(256), x + (size_t) (t0 + j) * ldx, n_in,
                              xq + (size_t) j * n_in, xd + (size_t) j * (n_in / 32));
                }
            }
        }
        if (n_out >= 128) {
            const dim3 grid((unsigned) ((n_out + 127) / 128), (unsigned) ((tn + 63) / 64));
            static const bool k2 = std::getenv("NC_GEMM_K2") && std::atoi(std::getenv("NC_GEMM_K2")) != 0;
            if (k2 && (n_in & 63) == 0 && (rb & 3) == 0 && (((uintptr_t) w) & 3) == 0) {
                hipLaunchKernelGGL(k_gemm_q8_0_128x64_k2, grid, dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, xq,
                                   xd, tn, y + (size_t) t0 * ldy, ldy, relu_c, ay);
            } else {
                hipLaunchKernelGGL(k_gemm_q8_0_128x64, grid, dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, xq,
                                   xd, tn, y + (size_t) t0 * ldy, ldy, relu_c, ay);
            }
        } else {
            const dim3 grid((unsigned) ((n_out + 63) / 64), (unsigned) ((tn + 63) / 64));
            hipLaunchKernelGGL(k_gemm_q8_0_sdot4, grid, dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, tn,
                               y + (size_t) t0 * ldy, ldy, relu_c, ay);
        }
    }
    NC_CHECK(hipGetLastError());
    return true;
}

bool gemm_f32(void * st, const float * w, int n_in, int n_out, const float * x, int ldx, int T, float * y, int ldy) {
    static const bool on = !std::getenv("NC_PREFILL_CANON") || std::atoi(std::getenv("NC_PREFILL_CANON")) == 0;
    if (!on || T <= 8 || n_in <= 0 || n_out <= 0 || (n_in & 31) != 0 || (ldx & 3) != 0 ||
        ((((uintptr_t) w) | ((uintptr_t) x)) & 15) != 0) {
        return false;
    }
    const dim3 grid((unsigned) ((n_out + 127) / 128), (unsigned) ((T + 127) / 128));
    hipLaunchKernelGGL(k_gemm_f32_128x128, grid, dim3(256), 0, (hipStream_t) st, w, n_in, n_out, x, ldx, T, y, ldy);
    NC_CHECK(hipGetLastError());
    return true;
}

bool quant_q8_rows(void * st, const float * x, int n_rows, int n_in, void * scratch, uint64_t scratch_bytes) {
    if (!scratch || n_rows <= 0 || n_in % 32 != 0) {
        return false;
    }
    const uint64_t xq_bytes = (((uint64_t) n_rows * n_in + 63ull) & ~63ull);
    const uint64_t need = xq_bytes + (uint64_t) n_rows * (uint64_t) (n_in / 32) * 4ull;
    if (need > scratch_bytes) {
        return false;
    }
    int8_t * xq = (int8_t *) scratch;
    float * xd = (float *) ((uint8_t *) scratch + xq_bytes);
    NC_LAUNCH(k_quant_q8_only, dim3((n_rows * (n_in / 32) + 7) / 8), dim3(256), x, n_rows * n_in, xq, xd);
    return true;
}

bool gemm_mxfp4_grouped_q8(void * st, const uint8_t * const * experts, uint64_t rb, int n_in, int n_out,
                           const void * x_scratch, uint64_t xq_stride_bytes, const int32_t * row_idx,
                           const int32_t * tiles, int n_tiles, float * y_f32, int ldy, void * out_q8,
                           uint64_t out_q8_bytes, int gn, float relu_c, int tile_w) {
    static const bool on = !std::getenv("NC_PREFILL_CANON") || std::atoi(std::getenv("NC_PREFILL_CANON")) == 0;
    if (!on || !x_scratch || gn <= 0 || n_tiles <= 0 || n_in % 32 != 0 || n_out <= 0) {
        return false;
    }
    const int8_t * xq = (const int8_t *) x_scratch;
    const float * xd = (const float *) ((const uint8_t *) x_scratch + xq_stride_bytes);
    const dim3 grid((unsigned) ((n_out + 127) / 128), (unsigned) n_tiles);
    if (out_q8 != nullptr) {
        if (n_out % 32 != 0) {
            return false;
        }
        const uint64_t yq_bytes = (((uint64_t) gn * n_out + 63ull) & ~63ull);
        const uint64_t need = yq_bytes + (uint64_t) gn * (uint64_t) (n_out / 32) * 4ull;
        if (need > out_q8_bytes) {
            return false;
        }
        int8_t * yq = (int8_t *) out_q8;
        float * yd = (float *) ((uint8_t *) out_q8 + yq_bytes);
        if (tile_w <= 32) {
            hipLaunchKernelGGL(k_gemm_mxfp4_128x32<true>, grid, dim3(128), 0, (hipStream_t) st, experts, rb, n_in,
                               n_out, xq, xd, row_idx, tiles, nullptr, ldy, yq, yd, relu_c);
        } else {
            hipLaunchKernelGGL(k_gemm_mxfp4_128x64<true>, grid, dim3(256), 0, (hipStream_t) st, experts, rb, n_in,
                               n_out, xq, xd, row_idx, tiles, nullptr, ldy, yq, yd, relu_c);
        }
    } else {
        if (tile_w <= 32) {
            hipLaunchKernelGGL(k_gemm_mxfp4_128x32<false>, grid, dim3(128), 0, (hipStream_t) st, experts, rb, n_in,
                               n_out, xq, xd, row_idx, tiles, y_f32, ldy, nullptr, nullptr, relu_c);
        } else {
            hipLaunchKernelGGL(k_gemm_mxfp4_128x64<false>, grid, dim3(256), 0, (hipStream_t) st, experts, rb, n_in,
                               n_out, xq, xd, row_idx, tiles, y_f32, ldy, nullptr, nullptr, relu_c);
        }
    }
    NC_CHECK(hipGetLastError());
    return true;
}

void copy_ace(void * st, void * dst, const void * src, uint64_t n) {
    if (n == 0) {
        return;
    }
    if (((((uintptr_t) dst) | ((uintptr_t) src) | n) & 15ull) == 0) {
        const uint64_t n16 = n >> 4;
        const unsigned g = (unsigned) std::min<uint64_t>(256, (n16 + 255) / 256);
        NC_LAUNCH(k_copy_ace_v4, dim3(g), dim3(256), (uint4 *) dst, (const uint4 *) src, n16);
        return;
    }
    if (((((uintptr_t) dst) | ((uintptr_t) src) | n) & 3ull) == 0) {
        const uint64_t n4 = n >> 2;
        const unsigned g = (unsigned) std::min<uint64_t>(256, (n4 + 255) / 256);
        NC_LAUNCH(k_copy_ace_u32, dim3(g), dim3(256), (uint32_t *) dst, (const uint32_t *) src, n4);
        return;
    }
    NC_CHECK(hipMemcpyAsync(dst, src, (size_t) n, hipMemcpyDefault, (hipStream_t) st));
}

bool gemm_mxfp4_grouped(void * st, const uint8_t * const * experts, uint64_t rb, int n_in, int n_out, const float * x,
                        int gn, const int32_t * tiles, int n_tiles, float * y, int ldy, float relu_c, void * scratch,
                        uint64_t scratch_bytes) {
    static const bool on = !std::getenv("NC_PREFILL_CANON") || std::atoi(std::getenv("NC_PREFILL_CANON")) == 0;
    if (!on || !scratch || gn <= 0 || n_tiles <= 0 || n_in % 32 != 0 || n_out <= 0) {
        return false;
    }
    const uint64_t xq_bytes = (((uint64_t) gn * n_in + 63ull) & ~63ull);
    const uint64_t need = xq_bytes + (uint64_t) gn * (uint64_t) (n_in / 32) * 4ull;
    if (need > scratch_bytes) {
        return false;
    }
    int8_t * xq = (int8_t *) scratch;
    float * xd = (float *) ((uint8_t *) scratch + xq_bytes);
    NC_LAUNCH(k_quant_q8_only, dim3((gn * (n_in / 32) + 7) / 8), dim3(256), x, gn * n_in, xq, xd);
    const dim3 grid((unsigned) ((n_out + 63) / 64), (unsigned) n_tiles);
    hipLaunchKernelGGL(k_gemm_mxfp4_grouped, grid, dim3(128), 0, (hipStream_t) st, experts, rb, n_in, n_out, xq, xd,
                       tiles, y, ldy, relu_c);
    NC_CHECK(hipGetLastError());
    return true;
}

void table_set(void * st, const uint8_t ** tab, const int32_t * idx, const uint8_t * const * val, int n) {
    if (n > 0) {
        NC_LAUNCH(k_table_set, dim3(blocks(n, 256)), dim3(256), tab, idx, val, n);
    }
}

void * event_new() {
    hipEvent_t e = nullptr;
    NC_CHECK(hipEventCreate(&e));
    return (void *) e;
}
void * event_new_sync() {
    hipEvent_t e = nullptr;
    NC_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    return (void *) e;
}
void * stream_new() {
    hipStream_t s = nullptr;
    NC_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    return (void *) s;
}
void stream_sync(void * st) { NC_CHECK(hipStreamSynchronize((hipStream_t) st)); }
int stream_state(void * st) {
    const hipError_t e = hipStreamQuery((hipStream_t) st);
    if (e == hipErrorNotReady) {
        (void) hipGetLastError();
        return 0;
    }
    return e == hipSuccess ? 1 : -(int) e;
}
bool event_done(void * ev) {
    const hipError_t e = hipEventQuery((hipEvent_t) ev);
    if (e == hipErrorNotReady) {
        (void) hipGetLastError();
        return false;
    }
    NC_CHECK(e);
    return true;
}
void event_sync(void * ev) { NC_CHECK(hipEventSynchronize((hipEvent_t) ev)); }
void stream_wait(void * st, void * ev) { NC_CHECK(hipStreamWaitEvent((hipStream_t) st, (hipEvent_t) ev, 0)); }
void event_record(void * st, void * ev) { NC_CHECK(hipEventRecord((hipEvent_t) ev, (hipStream_t) st)); }
float event_ms(void * a, void * b) {
    float ms = 0.0f;
    NC_CHECK(hipEventElapsedTime(&ms, (hipEvent_t) a, (hipEvent_t) b));
    return ms;
}

const uint8_t * host_device_ptr(const void * p) {
    void * d = nullptr;
    NC_CHECK(hipHostGetDevicePointer(&d, const_cast<void *>(p), 0));
    return (const uint8_t *) d;
}

bool host_register(const void * p, uint64_t n) {
#ifdef hipHostRegisterReadOnly
    const unsigned flags = hipHostRegisterReadOnly | hipHostRegisterMapped;
#else
    const unsigned flags = 0x08 | 0x02;
#endif
    if (hipHostRegister(const_cast<void *>(p), (size_t) n, flags) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return true;
}
void host_unregister(const void * p) {
    (void) hipHostUnregister(const_cast<void *>(p));
    (void) hipGetLastError();
}
void copy_h2d(void * st, void * dst, const void * src, uint64_t n) {
    NC_CHECK(hipMemcpyAsync(dst, src, (size_t) n, hipMemcpyHostToDevice, (hipStream_t) st));
}

// ---- the host stager's handshake (decode: the routing to the host, the staged experts' table patch back)

void * host_alloc_coherent(uint64_t n) {
    void * p = nullptr;
    NC_CHECK(hipHostMalloc(&p, (size_t) n, hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(p, 0, (size_t) n);
    return p;
}
// a stream of the highest priority (its own hardware queue: work on it never waits behind a spinning kernel)
void * stream_new_high() {
    int lo = 0, hi = 0;
    NC_CHECK(hipDeviceGetStreamPriorityRange(&lo, &hi));
    hipStream_t s = nullptr;
    NC_CHECK(hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi));
    return (void *) s;
}
void stream_wait_value(void * st, uint32_t * dptr, uint32_t v) {
    NC_CHECK(hipStreamWaitValue32((hipStream_t) st, dptr, v, hipStreamWaitValueGte, 0xffffffffu));
}
void stream_write_value(void * st, uint32_t * dptr, uint32_t v) {
    NC_CHECK(hipStreamWriteValue32((hipStream_t) st, dptr, v, 0));
}
// hsel[0..P) = sel, then (after a system fence) *hflag = v: the host's view of a layer's routing
__global__ void k_publish_sel(const int32_t * __restrict__ sel, int P, int32_t * hsel, uint32_t * hflag,
                              const uint32_t * __restrict__ tag) {
    const uint32_t v = *tag;
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        ((volatile int32_t *) hsel)[i] = sel[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(hflag, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}
void publish_sel(void * st, const int32_t * sel, int P, int32_t * hsel_dev, uint32_t * hflag_dev, const uint32_t * tag) {
    NC_LAUNCH(k_publish_sel, dim3(1), dim3(64), sel, P, hsel_dev, hflag_dev, tag);
}
// the stream waits (a one-thread kernel, so a HIP graph can hold it) until the host's flag reaches the step's tag
// *ok = 1 once *flag reaches *tag; *ok = 0 (and ++*n_late) when it has not after `ticks` of the 100 MHz clock: the
// stream never waits on the host for long (apply_patch then leaves the patch out - its misses take the usual path)
__global__ void k_wait_flag(const uint32_t * flag, const uint32_t * __restrict__ tag, uint32_t * ok, uint32_t * n_late,
                            uint64_t ticks) {
    const uint32_t v = *tag;
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    uint32_t got = 1;
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - v > 0x7fffffffu) {
        if (__builtin_amdgcn_s_memrealtime() - t0 > ticks) {
            got = 0;
            break;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    *ok = got;
    if (!got && n_late) {
        __hip_atomic_fetch_add(n_late, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}
void wait_flag(void * st, const uint32_t * flag_dev, const uint32_t * tag, uint32_t * ok, uint32_t * n_late,
               double timeout_ms) {
    NC_LAUNCH(k_wait_flag, dim3(1), dim3(1), flag_dev, tag, ok, n_late, (uint64_t) (timeout_ms * 1e5));
}

// lt = tab (2 NE entries), then the patch's entries: patch = [n, (e, up lo, up hi, down lo, down hi) * n] in
// host memory the host wrote before it let the stream go on
__global__ void k_apply_patch(const uint8_t * const * __restrict__ tab, const uint8_t ** __restrict__ lt, int NE,
                              const uint32_t * patch, const uint32_t * __restrict__ ok) {
    const volatile uint32_t * pv = (const volatile uint32_t *) patch;
    for (int i = threadIdx.x; i < 2 * NE; i += blockDim.x) {
        lt[i] = tab[i];
    }
    __syncthreads();
    const int n = *ok ? (int) pv[0] : 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const volatile uint32_t * q = pv + 1 + 5 * i;
        const int e = (int) q[0];
        lt[e] = (const uint8_t *) (((uint64_t) q[2] << 32) | q[1]);
        lt[NE + e] = (const uint8_t *) (((uint64_t) q[4] << 32) | q[3]);
    }
}
void apply_patch(void * st, const uint8_t * const * tab, const uint8_t ** lt, int NE, const uint32_t * patch_dev,
                 const uint32_t * ok) {
    NC_LAUNCH(k_apply_patch, dim3(1), dim3(256), tab, lt, NE, patch_dev, ok);
}

__global__ void __launch_bounds__(256) k_ablate_project(float * __restrict__ y, const float * __restrict__ dir,
                                                        int n, float scale) {
    __shared__ float red[8];
    const int row  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int wv   = tid >> 5;
    const int lane = tid & 31;
    float * yr = y + (size_t) row * (size_t) n;
    float dot = 0.0f;
    for (int i = tid; i < n; i += 256) {
        dot = fmaf(yr[i], dir[i], dot);
    }
    for (int o = 16; o > 0; o >>= 1) { dot += __shfl_xor(dot, o, 32); }
    if (lane == 0) { red[wv] = dot; }
    __syncthreads();
    if (wv == 0) {
        float s = (lane < 8) ? red[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) { s += __shfl_xor(s, o, 32); }
        if (lane == 0) { red[0] = scale * s; }
    }
    __syncthreads();
    const float k = red[0];
    for (int i = tid; i < n; i += 256) {
        yr[i] = fmaf(-k, dir[i], yr[i]);
    }
}

void ablate_project(void * st, float * y, const float * dir, int T, int n, float scale) {
    if (T <= 0 || scale == 0.0f || !dir) { return; }
    NC_LAUNCH(k_ablate_project, dim3((unsigned) T), dim3(256), y, dir, n, scale);
}

}  // namespace gpu
}  // namespace nc
