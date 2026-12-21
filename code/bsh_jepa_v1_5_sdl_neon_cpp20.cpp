// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 Andres Sebastian Pirolo (ORCID: 0009-0004-3899-1222)
// Licensed under the PolyForm Noncommercial License 1.0.0 International
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Concept DOI: https://doi.org/10.5281/zenodo.25432472
// Commercial licensing: lctrnc1@gmail.com | andrespirolo@gmail.com
//
// ============================================================================
// BSH v5.1 x NNS v3.0 x Exact Affine 2-Bit Bit-Serial GEMV — Version 1.5
// Interactive High-DPI Visualizer (C++20 + ARM NEON 128-bit + SDL3 / SDL2)
// Target: Samsung Galaxy Z Fold 8 (Android Cxxdroid) & Desktop Linux/ARM64
// Author: Professor Andres Sebastian Pirolo (ORCID: 0009-0004-3899-1222)
//
// Build in Cxxdroid (Settings -> Compiler flags):
//   SDL3: -O3 -std=c++20 -pthread -lSDL3
//   SDL2: -O3 -std=c++20 -pthread -lSDL2
//
// Controls (Touchscreen & Keyboard):
//   - Tap anywhere inside the 512x512 arena : Move Goal G to nearest test state & re-plan live
//   - [PREV EP] / [NEXT EP] (Left / Right)  : Switch test episode (auto-seeks active T push)
//   - [PLAY / PAUSE] (Space)                : Animate episode with live NEON CEM replanning
//   - [REPLAN CEM] (C)                      : Run fresh 4,608-step NEON CEM planning tick
//   - [NOISE: OFF/10%] (N)                  : Toggle 10% live simplicial code perturbation
//   - [SAVE BMP] (S)                        : Save lossless screenshot for manuscript v1.5
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define USE_ARM_NEON 1
#else
#define USE_ARM_NEON 0
#endif

// Auto-detect SDL3 vs SDL2 cleanly in C++20
#if defined(FORCE_SDL2)
  #include <SDL2/SDL.h>
  #define USE_SDL3 0
#elif defined(FORCE_SDL3)
  #include <SDL3/SDL.h>
  #define USE_SDL3 1
#elif __has_include(<SDL3/SDL.h>)
  #include <SDL3/SDL.h>
  #define USE_SDL3 1
#elif __has_include(<SDL2/SDL.h>)
  #include <SDL2/SDL.h>
  #define USE_SDL3 0
#else
  #include <SDL.h>
  #if defined(SDL_MAJOR_VERSION) && (SDL_MAJOR_VERSION >= 3)
    #define USE_SDL3 1
  #else
    #define USE_SDL3 0
  #endif
#endif

using namespace std;

// ============================================================================
// 1. CONSTANTES Y KERNELS SUB-BYTE (C++20 std::popcount + ARM NEON 128-BIT)
// ============================================================================
struct uvec4 {
    uint32_t x, y, z, w;
};

static constexpr uint32_t MASK30 = 0x3FFFFFFFu;
static constexpr uint32_t WALSH_MASKS[4] = {
    0x00000000u, 0x55555555u, 0x33333333u, 0x0F0F0F0Fu
};

static constexpr int D_TOPO_LUT[4][4] = {
    {0, 2, 2, 1},
    {2, 0, 2, 1},
    {2, 2, 0, 1},
    {1, 1, 1, 0}
};

inline int pop32(uint32_t v) noexcept { return std::popcount(v); }
inline int pop64(uint64_t v) noexcept { return std::popcount(v); }

inline int d_topo_swar_scalar(const uint64_t* __restrict__ wa, const uint64_t* __restrict__ wb, int num_words = 4) noexcept {
    constexpr uint64_t M_EVEN = 0x5555555555555555ULL;
    int d = 0;
    for (int w = 0; w < num_words; ++w) {
        const uint64_t a = wa[w], b = wb[w];
        const uint64_t diff = a ^ b;
        const uint64_t neq = (diff | (diff >> 1)) & M_EVEN;
        const uint64_t is3_a = (a & (a >> 1)) & M_EVEN;
        const uint64_t is3_b = (b & (b >> 1)) & M_EVEN;
        const uint64_t both_v = (neq & ~(is3_a | is3_b)) << 1;
        d += pop64(neq | both_v);
    }
    return d;
}

#if USE_ARM_NEON
inline uint32_t neon_hsum_u8_16(uint8x16_t v) noexcept {
#if defined(__aarch64__)
    return static_cast<uint32_t>(vaddlvq_u8(v));
#else
    uint16x8_t p16 = vpaddlq_u8(v);
    uint32x4_t p32 = vpaddlq_u16(p16);
    uint64x2_t p64 = vpaddlq_u32(p32);
    return static_cast<uint32_t>(vgetq_lane_u64(p64, 0) + vgetq_lane_u64(p64, 1));
#endif
}

inline int d_topo_swar_neon(const uint64_t* __restrict__ wa, const uint64_t* __restrict__ wb) noexcept {
    const uint64x2_t m_even = vdupq_n_u64(0x5555555555555555ULL);

    uint64x2_t a0 = vld1q_u64(wa);
    uint64x2_t b0 = vld1q_u64(wb);
    uint64x2_t diff0 = veorq_u64(a0, b0);
    uint64x2_t neq0  = vandq_u64(vorrq_u64(diff0, vshrq_n_u64(diff0, 1)), m_even);
    uint64x2_t s3a0  = vandq_u64(vandq_u64(a0, vshrq_n_u64(a0, 1)), m_even);
    uint64x2_t s3b0  = vandq_u64(vandq_u64(b0, vshrq_n_u64(b0, 1)), m_even);
    uint64x2_t bv0   = vshlq_n_u64(vbicq_u64(neq0, vorrq_u64(s3a0, s3b0)), 1);
    uint8x16_t c0    = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(neq0, bv0)));

    uint64x2_t a1 = vld1q_u64(wa + 2);
    uint64x2_t b1 = vld1q_u64(wb + 2);
    uint64x2_t diff1 = veorq_u64(a1, b1);
    uint64x2_t neq1  = vandq_u64(vorrq_u64(diff1, vshrq_n_u64(diff1, 1)), m_even);
    uint64x2_t s3a1  = vandq_u64(vandq_u64(a1, vshrq_n_u64(a1, 1)), m_even);
    uint64x2_t s3b1  = vandq_u64(vandq_u64(b1, vshrq_n_u64(b1, 1)), m_even);
    uint64x2_t bv1   = vshlq_n_u64(vbicq_u64(neq1, vorrq_u64(s3a1, s3b1)), 1);
    uint8x16_t c1    = vcntq_u8(vreinterpretq_u8_u64(vorrq_u64(neq1, bv1)));

    return static_cast<int>(neon_hsum_u8_16(vaddq_u8(c0, c1)));
}
#endif

inline int d_topo_fast(const uint64_t* __restrict__ wa, const uint64_t* __restrict__ wb) noexcept {
#if USE_ARM_NEON
    return d_topo_swar_neon(wa, wb);
#else
    return d_topo_swar_scalar(wa, wb, 4);
#endif
}

inline float state3_fraction(const uint64_t z[4], int T = 126) noexcept {
    int cnt = 0;
    for (int t = 0; t < T; ++t) {
        if (((z[t >> 5] >> ((t & 31) << 1)) & 3ULL) == 3ULL) cnt++;
    }
    return 100.0f * static_cast<float>(cnt) / static_cast<float>(T);
}

// ============================================================================
// 2. NNS v3.0 FULL-RANK 64/64 (10 MOLS AG(2,GF(4)) + 6 MARGINALES)
// ============================================================================
inline void eval_block_64_v3_scalar(uvec4 w, uvec4 x, int32_t* __restrict__ acc) noexcept {
    const uint32_t x0 = x.x, x1 = x.y, x2 = x.z, x3 = x.w & MASK30;
    for (int mw = 0; mw < 4; ++mw) {
        const uint32_t m = WALSH_MASKS[mw];
        const uint32_t w0 = w.x ^ m;
        const uint32_t w1 = w.y ^ m;
        const uint32_t w2 = w.z ^ m;
        const uint32_t w3 = (w.w ^ m) & MASK30;

        const int c00 = pop32(~(w0 ^ x0)), c01 = pop32(~(w0 ^ x1)), c02 = pop32(~(w0 ^ x2)), c03 = pop32((~(w0 ^ x3)) & MASK30);
        const int c10 = pop32(~(w1 ^ x0)), c11 = pop32(~(w1 ^ x1)), c12 = pop32(~(w1 ^ x2)), c13 = pop32((~(w1 ^ x3)) & MASK30);
        const int c20 = pop32(~(w2 ^ x0)), c21 = pop32(~(w2 ^ x1)), c22 = pop32(~(w2 ^ x2)), c23 = pop32((~(w2 ^ x3)) & MASK30);
        const int c30 = pop32((~(w3 ^ x0)) & MASK30), c31 = pop32((~(w3 ^ x1)) & MASK30), c32 = pop32((~(w3 ^ x2)) & MASK30), c33 = pop32((~(w3 ^ x3)) & MASK30);

        int32_t* a = acc + (mw << 4);
        a[0]  += c00 + c11 + c22 + c33; a[1]  += c10 + c01 + c32 + c23;
        a[2]  += c20 + c31 + c02 + c13; a[3]  += c30 + c21 + c12 + c03;
        a[4]  += c00 + c21 + c32 + c13; a[5]  += c10 + c31 + c22 + c03;
        a[6]  += c20 + c01 + c12 + c33; a[7]  += c00 + c31 + c12 + c23;
        a[8]  += c10 + c21 + c02 + c33; a[9]  += c20 + c11 + c32 + c03;
        a[10] += c00 + c01 + c02 + c03; a[11] += c10 + c11 + c12 + c13;
        a[12] += c20 + c21 + c22 + c23; a[13] += c00 + c10 + c20 + c30;
        a[14] += c01 + c11 + c21 + c31; a[15] += c02 + c12 + c22 + c32;
    }
}

#if USE_ARM_NEON
inline uint32x4_t popcount_u32x4_neon(uint32x4_t v) noexcept {
    uint8x16_t b = vcntq_u8(vreinterpretq_u8_u32(v));
    return vpaddlq_u16(vpaddlq_u8(b));
}

inline void eval_block_64_v3_neon(uvec4 w, uvec4 x, int32_t* __restrict__ acc) noexcept {
    alignas(16) const uint32_t x_arr[4] = {x.x, x.y, x.z, x.w & MASK30};
    alignas(16) const uint32_t m_last_arr[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, MASK30};
    const uint32x4_t vx = vld1q_u32(x_arr);
    const uint32x4_t vm_last = vld1q_u32(m_last_arr);
    const uint32x4_t vm_all30 = vdupq_n_u32(MASK30);

    for (int mw = 0; mw < 4; ++mw) {
        const uint32x4_t vm = vdupq_n_u32(WALSH_MASKS[mw]);
        alignas(16) const uint32_t w_arr[4] = {w.x, w.y, w.z, w.w};
        uint32x4_t vw = vandq_u32(veorq_u32(vld1q_u32(w_arr), vm), vm_last);

#if defined(__aarch64__)
        uint32x4_t bw0 = vdupq_laneq_u32(vw, 0);
        uint32x4_t bw1 = vdupq_laneq_u32(vw, 1);
        uint32x4_t bw2 = vdupq_laneq_u32(vw, 2);
        uint32x4_t bw3 = vdupq_laneq_u32(vw, 3);
#else
        uint32x4_t bw0 = vdupq_n_u32(vgetq_lane_u32(vw, 0));
        uint32x4_t bw1 = vdupq_n_u32(vgetq_lane_u32(vw, 1));
        uint32x4_t bw2 = vdupq_n_u32(vgetq_lane_u32(vw, 2));
        uint32x4_t bw3 = vdupq_n_u32(vgetq_lane_u32(vw, 3));
#endif

        uint32x4_t r0 = popcount_u32x4_neon(vandq_u32(vmvnq_u32(veorq_u32(bw0, vx)), vm_last));
        uint32x4_t r1 = popcount_u32x4_neon(vandq_u32(vmvnq_u32(veorq_u32(bw1, vx)), vm_last));
        uint32x4_t r2 = popcount_u32x4_neon(vandq_u32(vmvnq_u32(veorq_u32(bw2, vx)), vm_last));
        uint32x4_t r3 = popcount_u32x4_neon(vandq_u32(vmvnq_u32(veorq_u32(bw3, vx)), vm_all30));

        alignas(16) uint32_t c[16];
        vst1q_u32(c + 0, r0); vst1q_u32(c + 4, r1); vst1q_u32(c + 8, r2); vst1q_u32(c + 12, r3);

        int32_t* a = acc + (mw << 4);
        a[0]  += static_cast<int32_t>(c[0]  + c[5]  + c[10] + c[15]);
        a[1]  += static_cast<int32_t>(c[4]  + c[1]  + c[14] + c[11]);
        a[2]  += static_cast<int32_t>(c[8]  + c[13] + c[2]  + c[7]);
        a[3]  += static_cast<int32_t>(c[12] + c[9]  + c[6]  + c[3]);
        a[4]  += static_cast<int32_t>(c[0]  + c[9]  + c[14] + c[7]);
        a[5]  += static_cast<int32_t>(c[4]  + c[13] + c[10] + c[3]);
        a[6]  += static_cast<int32_t>(c[8]  + c[1]  + c[6]  + c[15]);
        a[7]  += static_cast<int32_t>(c[0]  + c[13] + c[6]  + c[11]);
        a[8]  += static_cast<int32_t>(c[4]  + c[9]  + c[2]  + c[15]);
        a[9]  += static_cast<int32_t>(c[8]  + c[5]  + c[14] + c[3]);
        a[10] += static_cast<int32_t>(c[0]  + c[1]  + c[2]  + c[3]);
        a[11] += static_cast<int32_t>(c[4]  + c[5]  + c[6]  + c[7]);
        a[12] += static_cast<int32_t>(c[8]  + c[9]  + c[10] + c[11]);
        a[13] += static_cast<int32_t>(c[0]  + c[4]  + c[8]  + c[12]);
        a[14] += static_cast<int32_t>(c[1]  + c[5]  + c[9]  + c[13]);
        a[15] += static_cast<int32_t>(c[2]  + c[6]  + c[10] + c[14]);
    }
}
#endif

inline void eval_block_64_v3_fast(uvec4 w, uvec4 x, int32_t* __restrict__ acc) noexcept {
#if USE_ARM_NEON
    eval_block_64_v3_neon(w, x, acc);
#else
    eval_block_64_v3_scalar(w, x, acc);
#endif
}

// ============================================================================
// 3. EXACT AFFINE 2-BIT BIT-SERIAL GEMV (DEFERRED EPILOGUE WIDENING NEON)
// ============================================================================
inline void quantize_relu_to_u2_planes(
    const float* __restrict__ h, int K,
    uint64_t* __restrict__ A1, uint64_t* __restrict__ A0,
    float& out_scale, int32_t& out_Sq
) noexcept {
    float max_v = 1e-6f;
#if USE_ARM_NEON
    float32x4_t vmax_vec = vdupq_n_f32(1e-6f);
    int k = 0;
    for (; k + 4 <= K; k += 4) vmax_vec = vmaxq_f32(vmax_vec, vld1q_f32(h + k));
#if defined(__aarch64__)
    max_v = vmaxvq_f32(vmax_vec);
#else
    float32x2_t m2 = vmax_f32(vget_low_f32(vmax_vec), vget_high_f32(vmax_vec));
    m2 = vpmax_f32(m2, m2);
    max_v = vget_lane_f32(m2, 0);
#endif
    for (; k < K; ++k) if (h[k] > max_v) max_v = h[k];
#else
    for (int k = 0; k < K; ++k) if (h[k] > max_v) max_v = h[k];
#endif

    const float inv_step = 3.0f / max_v;
    out_scale = max_v / 3.0f;

    const int W64 = K >> 6;
    int32_t pop1 = 0, pop0 = 0;
    for (int w = 0; w < W64; ++w) {
        uint64_t p1 = 0ULL, p0 = 0ULL;
        const float* hp = h + (w << 6);
        for (int b = 0; b < 64; ++b) {
            int q = static_cast<int>(hp[b] * inv_step + 0.5f);
            if (q > 3) q = 3;
            p1 |= (static_cast<uint64_t>((q >> 1) & 1) << b);
            p0 |= (static_cast<uint64_t>(q & 1) << b);
        }
        A1[w] = p1; A0[w] = p0;
        pop1 += pop64(p1); pop0 += pop64(p0);
    }
    out_Sq = (pop1 << 1) + pop0;
}

inline void gemv_affine_2bit_scalar_add(
    const uint64_t* __restrict__ W1, const uint64_t* __restrict__ W0,
    const float* __restrict__ row_scale, const float* __restrict__ b_out,
    const uint64_t* __restrict__ A1, const uint64_t* __restrict__ A0,
    float act_scale, int32_t Sq, int M, int K, float* __restrict__ y_accum
) noexcept {
    const int W64 = K >> 6;
    const int32_t three_Sq = 3 * Sq;
    for (int r = 0; r < M; ++r) {
        const uint64_t* w1 = W1 + static_cast<size_t>(r) * W64;
        const uint64_t* w0 = W0 + static_cast<size_t>(r) * W64;
        int32_t c11 = 0, cmid = 0, c00 = 0;
        for (int w = 0; w < W64; ++w) {
            const uint64_t p1 = w1[w], p0 = w0[w];
            const uint64_t q1 = A1[w], q0 = A0[w];
            c11  += pop64(p1 & q1);
            cmid += pop64(p1 & q0) + pop64(p0 & q1);
            c00  += pop64(p0 & q0);
        }
        const int32_t dot_u2 = (c11 << 2) + (cmid << 1) + c00;
        const int32_t dot_signed = (dot_u2 << 1) - three_Sq;
        y_accum[r] += b_out[r] + (row_scale[r] * act_scale) * static_cast<float>(dot_signed);
    }
}

#if USE_ARM_NEON
inline void gemv_affine_2bit_neon_add(
    const uint64_t* __restrict__ W1, const uint64_t* __restrict__ W0,
    const float* __restrict__ row_scale, const float* __restrict__ b_out,
    const uint64_t* __restrict__ A1, const uint64_t* __restrict__ A0,
    float act_scale, int32_t Sq, int M, int K, float* __restrict__ y_accum
) noexcept {
    const int W64 = K >> 6;
    const int32_t three_Sq = 3 * Sq;
    for (int r = 0; r < M; ++r) {
        const uint64_t* w1 = W1 + static_cast<size_t>(r) * W64;
        const uint64_t* w0 = W0 + static_cast<size_t>(r) * W64;
        int32_t c11 = 0, cmid = 0, c00 = 0;
        int w = 0;
        while (w + 2 <= W64) {
            int chunk_end = min(W64 & ~1, w + 28);
            uint8x16_t a11  = vdupq_n_u8(0);
            uint8x16_t amid = vdupq_n_u8(0);
            uint8x16_t a00  = vdupq_n_u8(0);
            for (; w < chunk_end; w += 2) {
                uint64x2_t p1 = vld1q_u64(w1 + w), p0 = vld1q_u64(w0 + w);
                uint64x2_t q1 = vld1q_u64(A1 + w), q0 = vld1q_u64(A0 + w);
                a11  = vaddq_u8(a11,  vcntq_u8(vreinterpretq_u8_u64(vandq_u64(p1, q1))));
                amid = vaddq_u8(amid, vcntq_u8(vreinterpretq_u8_u64(vandq_u64(p1, q0))));
                amid = vaddq_u8(amid, vcntq_u8(vreinterpretq_u8_u64(vandq_u64(p0, q1))));
                a00  = vaddq_u8(a00,  vcntq_u8(vreinterpretq_u8_u64(vandq_u64(p0, q0))));
            }
            c11  += static_cast<int32_t>(neon_hsum_u8_16(a11));
            cmid += static_cast<int32_t>(neon_hsum_u8_16(amid));
            c00  += static_cast<int32_t>(neon_hsum_u8_16(a00));
        }
        for (; w < W64; ++w) {
            const uint64_t p1 = w1[w], p0 = w0[w], q1 = A1[w], q0 = A0[w];
            c11  += pop64(p1 & q1);
            cmid += pop64(p1 & q0) + pop64(p0 & q1);
            c00  += pop64(p0 & q0);
        }
        const int32_t dot_u2 = (c11 << 2) + (cmid << 1) + c00;
        const int32_t dot_signed = (dot_u2 << 1) - three_Sq;
        y_accum[r] += b_out[r] + (row_scale[r] * act_scale) * static_cast<float>(dot_signed);
    }
}
#endif

inline void gemv_affine_2bit_fast_add(
    const uint64_t* __restrict__ W1, const uint64_t* __restrict__ W0,
    const float* __restrict__ row_scale, const float* __restrict__ b_out,
    const uint64_t* __restrict__ A1, const uint64_t* __restrict__ A0,
    float act_scale, int32_t Sq, int M, int K, float* __restrict__ y_accum
) noexcept {
#if USE_ARM_NEON
    gemv_affine_2bit_neon_add(W1, W0, row_scale, b_out, A1, A0, act_scale, Sq, M, K, y_accum);
#else
    gemv_affine_2bit_scalar_add(W1, W0, row_scale, b_out, A1, A0, act_scale, Sq, M, K, y_accum);
#endif
}

// ============================================================================
// 4. EMPAQUETADORES BSH v5.1 Y CODIFICACION SIMPLICIAL
// ============================================================================
inline void pack_bsh126_onehot_4uvec4(const uint64_t z[4], uvec4 out_blk[4]) noexcept {
    uint32_t lanes[4][4] = {{0}};
    for (int t = 0; t < 126; ++t) {
        const int s = static_cast<int>((z[t >> 5] >> ((t & 31) << 1)) & 3ULL);
        const int k = (t << 2) + s;
        const int b = k / 126;
        const int r = k - b * 126;
        lanes[b][r >> 5] |= (1u << (r & 31));
    }
    for (int b = 0; b < 4; ++b) out_blk[b] = {lanes[b][0], lanes[b][1], lanes[b][2], lanes[b][3] & MASK30};
}

inline uvec4 pack_pair_thermometer(float v0, float v1) noexcept {
    const int k0 = clamp(static_cast<int>(lroundf(v0 * 63.0f)), 0, 63);
    const int k1 = clamp(static_cast<int>(lroundf(v1 * 63.0f)), 0, 63);
    uint32_t lanes[4] = {0, 0, 0, 0};
    for (int i = 0; i < k0; ++i) lanes[i >> 5] |= (1u << (i & 31));
    for (int i = 0; i < k1; ++i) { const int pos = 63 + i; lanes[pos >> 5] |= (1u << (pos & 31)); }
    return {lanes[0], lanes[1], lanes[2], lanes[3] & MASK30};
}

inline void pack_action_2uvec4(float ax, float ay, uvec4 out_blk[2]) noexcept {
    out_blk[0] = pack_pair_thermometer(ax, ay);
    out_blk[1] = pack_pair_thermometer(0.5f * (ax + ay), 0.5f * (ax - ay + 1.0f));
}

inline void encode_from_u_act_to_z252(
    const float* __restrict__ u_act, const float* __restrict__ hn_v_act,
    const int* __restrict__ tri_act_idx, const float* __restrict__ hn_b,
    int T, uint64_t out_z[4]
) noexcept {
    out_z[0] = out_z[1] = out_z[2] = out_z[3] = 0ULL;
    constexpr float INV3 = 1.0f / 3.0f;
    for (int t = 0; t < T; ++t) {
        const int iu = tri_act_idx[3 * t + 0];
        const int iv = tri_act_idx[3 * t + 1];
        const int iw = tri_act_idx[3 * t + 2];
        const float su = u_act[iu], sv = u_act[iv], sw = u_act[iw];
        const float phi_u = hn_v_act[iu] - su;
        const float phi_v = hn_v_act[iv] - sv;
        const float phi_w = hn_v_act[iw] - sw;
        const float phi_b = hn_b[t] - (su + sv + sw) * INV3;
        uint8_t bs = 0; float bp = phi_u;
        if (phi_v < bp) { bp = phi_v; bs = 1; }
        if (phi_w < bp) { bp = phi_w; bs = 2; }
        if (phi_b < bp) { bs = 3; }
        out_z[t >> 5] |= (static_cast<uint64_t>(bs) << ((t & 31) << 1));
    }
}

// ============================================================================
// 5. MOTOR JEPA MOVIL + PLANIFICADOR CEM MULTIHILO (34.50 KB)
// ============================================================================
struct EpisodeSpan {
    int ep_id;
    int start_idx;
    int length;
    int best_step;       // step inside episode with clearest T-block push
    float max_t_disp;    // max T-block displacement over 8 steps
};

struct LivePlanResult {
    static constexpr int H = 6;
    static constexpr int N_VIS_ELITES = 24;
    double cem_ms = 0.0;
    float cmd_x = 256.0f, cmd_y = 256.0f;
    float best_cost = 0.0f;
    // Open-loop rollout using dataset actions (H=0..6)
    array<array<float, 6>, H + 1> ol_pred{};
    array<int, H + 1> ol_dtopo{};
    // Clean endpoint basin of top 24 CEM elites + best CEM trajectory
    array<array<float, 2>, N_VIS_ELITES> elite_end_xy{};
    array<array<float, 2>, H + 1> best_agent_xy{};
    array<float, 6> best_final_pred{};
};

struct MobileJEPA {
    int num_rows = 16, n_act = 128, T = 126, n_test = 0;
    bool loaded_real = false;
    string source_path;

    vector<uint32_t> W_u32;
    vector<float>    bn_s, bn_b, rs, bo, hn_v_act, hn_b;
    vector<uint64_t> W1, W0;
    vector<int32_t>  tri_idx;
    vector<float>    probe_coef, probe_bias;
    vector<uint64_t> codes_te;
    vector<float>    u_te, states_te, act_te;
    vector<int32_t>  ep_te;
    vector<EpisodeSpan> episodes;

    template <typename Elem>
    static bool read_vec(ifstream& ifs, vector<Elem>& v, size_t count) {
        v.resize(count);
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v.data()), static_cast<streamsize>(count * sizeof(Elem))));
    }

    void index_episodes() {
        episodes.clear();
        if (n_test <= 0) return;
        int cur_ep = ep_te[0], st = 0;
        for (int i = 1; i <= n_test; ++i) {
            if (i == n_test || ep_te[i] != cur_ep) {
                const int len = i - st;
                if (len >= 12) {
                    int best_s = 2;
                    float best_score = -1.0f;
                    float best_t_disp = 0.0f;
                    for (int s = 2; s + 8 < len; ++s) {
                        const int i0 = st + s;
                        const int i1 = st + s + 8;
                        const float t_disp = hypotf(states_te[5*i1+2] - states_te[5*i0+2], states_te[5*i1+3] - states_te[5*i0+3]);
                        const float a_disp = hypotf(states_te[5*i1+0] - states_te[5*i0+0], states_te[5*i1+1] - states_te[5*i0+1]);
                        const float score = t_disp * 2.0f + a_disp * 0.4f;
                        if (score > best_score) { best_score = score; best_s = s; best_t_disp = t_disp; }
                    }
                    episodes.push_back({cur_ep, st, len, best_s, best_t_disp});
                }
                if (i < n_test) { cur_ep = ep_te[i]; st = i; }
            }
        }
        // Sort episodes by T-block motion so Episode 0 on startup is an active, crystal-clear push!
        stable_sort(episodes.begin(), episodes.end(), [](const EpisodeSpan& a, const EpisodeSpan& b) {
            return a.max_t_disp > b.max_t_disp;
        });
    }

    bool load_binary(const string& path) {
        ifstream ifs(path, ios::binary);
        if (!ifs) return false;
        int32_t hdr[8] = {0};
        if (!ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return false;
        if (hdr[0] != 0x4A455041) return false;
        num_rows = hdr[2]; n_act = hdr[3]; T = hdr[4]; n_test = hdr[5];
        const int F = num_rows * 64, W64 = F >> 6;
        bool ok = true;
        ok &= read_vec(ifs, W_u32,      static_cast<size_t>(num_rows) * 10 * 4);
        ok &= read_vec(ifs, bn_s,       static_cast<size_t>(F));
        ok &= read_vec(ifs, bn_b,       static_cast<size_t>(F));
        ok &= read_vec(ifs, W1,         static_cast<size_t>(n_act) * W64);
        ok &= read_vec(ifs, W0,         static_cast<size_t>(n_act) * W64);
        ok &= read_vec(ifs, rs,         static_cast<size_t>(n_act));
        ok &= read_vec(ifs, bo,         static_cast<size_t>(n_act));
        ok &= read_vec(ifs, hn_v_act,   static_cast<size_t>(n_act));
        ok &= read_vec(ifs, tri_idx,    static_cast<size_t>(T) * 3);
        ok &= read_vec(ifs, hn_b,       static_cast<size_t>(T));
        ok &= read_vec(ifs, probe_coef, static_cast<size_t>(6) * (T * 4));
        ok &= read_vec(ifs, probe_bias, 6);
        ok &= read_vec(ifs, codes_te,   static_cast<size_t>(n_test) * 4);
        ok &= read_vec(ifs, u_te,       static_cast<size_t>(n_test) * n_act);
        ok &= read_vec(ifs, states_te,  static_cast<size_t>(n_test) * 5);
        ok &= read_vec(ifs, act_te,     static_cast<size_t>(n_test) * 2);
        ok &= read_vec(ifs, ep_te,      static_cast<size_t>(n_test));
        loaded_real = ok;
        if (ok) { source_path = path; index_episodes(); }
        return ok;
    }

    void init_synthetic() {
        loaded_real = false; source_path = "SYNTHETIC_DEMO";
        num_rows = 16; n_act = 128; T = 126; n_test = 40;
        const int F = num_rows * 64, W64 = F >> 6;
        mt19937_64 rng(42);
        uniform_real_distribution<float> uf(-0.05f, 0.05f);
        W_u32.resize(static_cast<size_t>(num_rows) * 10 * 4);
        for (size_t i = 0; i < W_u32.size(); ++i) W_u32[i] = static_cast<uint32_t>(rng()) & ((i % 4 == 3) ? MASK30 : 0xFFFFFFFFu);
        bn_s.assign(F, 0.04f); bn_b.assign(F, -10.0f);
        W1.resize(static_cast<size_t>(n_act) * W64); W0.resize(static_cast<size_t>(n_act) * W64);
        for (size_t i = 0; i < W1.size(); ++i) { W1[i] = rng(); W0[i] = rng(); }
        rs.assign(n_act, 0.01f); bo.assign(n_act, 0.0f); hn_v_act.assign(n_act, 0.5f);
        tri_idx.resize(static_cast<size_t>(T) * 3);
        for (int t = 0; t < T; ++t) { tri_idx[3*t] = (3*t)%n_act; tri_idx[3*t+1] = (3*t+1)%n_act; tri_idx[3*t+2] = (3*t+2)%n_act; }
        hn_b.assign(T, 0.42f);
        probe_coef.assign(static_cast<size_t>(6) * T * 4, 0.0f);
        probe_bias = {0.45f, 0.45f, 0.55f, 0.55f, 1.0f, 0.0f};
        codes_te.resize(static_cast<size_t>(n_test) * 4);
        u_te.resize(static_cast<size_t>(n_test) * n_act);
        states_te.resize(static_cast<size_t>(n_test) * 5);
        act_te.resize(static_cast<size_t>(n_test) * 2);
        ep_te.assign(n_test, 0);
        for (int i = 0; i < n_test; ++i) {
            float t_ang = static_cast<float>(i) * 0.12f;
            states_te[5*i+0] = 170.0f + 90.0f * cosf(t_ang);
            states_te[5*i+1] = 220.0f + 70.0f * sinf(t_ang);
            states_te[5*i+2] = 240.0f + 55.0f * cosf(t_ang * 0.7f);
            states_te[5*i+3] = 260.0f + 45.0f * sinf(t_ang * 0.7f);
            states_te[5*i+4] = 0.25f * sinf(t_ang);
            act_te[2*i+0] = clamp(states_te[5*i+0] / 512.0f, 0.05f, 0.95f);
            act_te[2*i+1] = clamp(states_te[5*i+1] / 512.0f, 0.05f, 0.95f);
            for (int m = 0; m < n_act; ++m) u_te[static_cast<size_t>(i)*n_act + m] = uf(rng);
            encode_from_u_act_to_z252(&u_te[static_cast<size_t>(i)*n_act], hn_v_act.data(), tri_idx.data(), hn_b.data(), T, &codes_te[static_cast<size_t>(i)*4]);
        }
        index_episodes();
    }

    array<float, 6> decode_probe_6d(const uint64_t z[4]) const noexcept {
        array<float, 6> y = {probe_bias[0], probe_bias[1], probe_bias[2], probe_bias[3], probe_bias[4], probe_bias[5]};
        const int feat_dim = T * 4;
        for (int t = 0; t < T; ++t) {
            const int s = static_cast<int>((z[t >> 5] >> ((t & 31) << 1)) & 3ULL);
            const int col = (t << 2) + s;
            for (int d = 0; d < 6; ++d) y[d] += probe_coef[static_cast<size_t>(d) * feat_dim + col];
        }
        for (int d = 0; d < 4; ++d) y[d] = clamp(y[d] * 512.0f, 8.0f, 504.0f);
        return y;
    }

    inline void step_world_model(
        const uint64_t zp[4], const uint64_t zc[4], float ax, float ay,
        float* __restrict__ u_hat, uint64_t zn[4],
        float* __restrict__ h_act, uint64_t* __restrict__ A1, uint64_t* __restrict__ A0
    ) const noexcept {
        const int F = num_rows * 64;
        uvec4 Xblk[10];
        pack_bsh126_onehot_4uvec4(zp, &Xblk[0]);
        pack_bsh126_onehot_4uvec4(zc, &Xblk[4]);
        pack_action_2uvec4(ax, ay, &Xblk[8]);

        for (int r = 0; r < num_rows; ++r) {
            int32_t acc[64] = {0};
            const uint32_t* w_row = &W_u32[static_cast<size_t>(r) * 10 * 4];
            for (int b = 0; b < 10; ++b) {
                const uint32_t* wp = w_row + (b << 2);
                eval_block_64_v3_fast({wp[0], wp[1], wp[2], wp[3] & MASK30}, Xblk[b], acc);
            }
            const int base = r << 6;
#if USE_ARM_NEON
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            for (int k = 0; k < 64; k += 4) {
                float32x4_t va = vcvtq_f32_s32(vld1q_s32(acc + k));
                float32x4_t vs = vld1q_f32(bn_s.data() + base + k);
                float32x4_t vb = vld1q_f32(bn_b.data() + base + k);
                vst1q_f32(h_act + base + k, vmaxq_f32(vfmaq_f32(vb, va, vs), vzero));
            }
#else
            for (int k = 0; k < 64; ++k) {
                const int f = base + k;
                const float v = bn_s[f] * static_cast<float>(acc[k]) + bn_b[f];
                h_act[f] = (v > 0.0f) ? v : 0.0f;
            }
#endif
        }
        float act_scale = 0.0f; int32_t Sq = 0;
        quantize_relu_to_u2_planes(h_act, F, A1, A0, act_scale, Sq);
        gemv_affine_2bit_fast_add(W1.data(), W0.data(), rs.data(), bo.data(), A1, A0, act_scale, Sq, n_act, F, u_hat);
        encode_from_u_act_to_z252(u_hat, hn_v_act.data(), tri_idx.data(), hn_b.data(), T, zn);
    }

    double rollout_cem_batch(
        const uint64_t z_prev_init[4], const uint64_t z_curr_init[4], const float* u_curr_init,
        const uint64_t z_goal[4], const float* action_seqs,
        int P, int H, int n_threads, float* out_costs
    ) const {
        const int F = num_rows * 64, W64 = F >> 6;
        const float inv_2T = 1.0f / static_cast<float>(2 * T);
        auto worker = [&](int pb, int pe) {
            vector<float> h_act(F), u_hat(n_act);
            vector<uint64_t> A1(W64), A0(W64);
            for (int p = pb; p < pe; ++p) {
                uint64_t zp[4], zc[4], zn[4];
                memcpy(zp, z_prev_init, 32); memcpy(zc, z_curr_init, 32);
                memcpy(u_hat.data(), u_curr_init, static_cast<size_t>(n_act) * sizeof(float));
                float total_cost = 0.0f;
                for (int h = 0; h < H; ++h) {
                    const float* ap = &action_seqs[(static_cast<size_t>(p) * H + h) * 2];
                    step_world_model(zp, zc, ap[0], ap[1], u_hat.data(), zn, h_act.data(), A1.data(), A0.data());
                    memcpy(zp, zc, 32); memcpy(zc, zn, 32);
                    const float step_e = static_cast<float>(d_topo_fast(zc, z_goal)) * inv_2T;
                    total_cost += (h == H - 1) ? (4.0f * step_e) : step_e;
                }
                out_costs[p] = total_cost;
            }
        };
        auto t0 = chrono::high_resolution_clock::now();
        if (n_threads <= 1 || P < 16) {
            worker(0, P);
        } else {
            const int nt = min(n_threads, P);
            vector<thread> pool; pool.reserve(nt);
            const int chunk = (P + nt - 1) / nt;
            for (int ti = 0; ti < nt; ++ti) {
                const int pb = ti * chunk, pe = min(P, pb + chunk);
                if (pb < pe) pool.emplace_back(worker, pb, pe);
            }
            for (auto& th : pool) th.join();
        }
        auto t1 = chrono::high_resolution_clock::now();
        return chrono::duration<double, milli>(t1 - t0).count();
    }

    pair<int, float> verify_parity() const {
        mt19937_64 rng(999);
        int diffs = 0;
        for (int i = 0; i < 4000; ++i) {
            uint64_t a[4] = {rng(), rng(), rng(), rng()}, b[4] = {rng(), rng(), rng(), rng()};
            int d_lut = 0;
            for (int w = 0; w < 4; ++w)
                for (int bit = 0; bit < 64; bit += 2)
                    d_lut += D_TOPO_LUT[(a[w] >> bit) & 3ULL][(b[w] >> bit) & 3ULL];
            if (d_lut != d_topo_fast(a, b)) diffs++;
        }
        float max_d = 0.0f;
#if USE_ARM_NEON
        uvec4 w = {static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()) & MASK30};
        uvec4 x = {static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()) & MASK30};
        int32_t as[64] = {0}, an[64] = {0};
        eval_block_64_v3_scalar(w, x, as); eval_block_64_v3_neon(w, x, an);
        for (int k = 0; k < 64; ++k) if (as[k] != an[k]) diffs++;
        const int F = num_rows * 64, W64 = F >> 6;
        vector<float> h(F), ys(n_act, 0.0f), yn(n_act, 0.0f);
        uniform_real_distribution<float> uf(0.0f, 3.0f);
        for (int k = 0; k < F; ++k) h[k] = uf(rng);
        vector<uint64_t> A1(W64), A0(W64);
        float asc = 0.0f; int32_t Sq = 0;
        quantize_relu_to_u2_planes(h.data(), F, A1.data(), A0.data(), asc, Sq);
        gemv_affine_2bit_scalar_add(W1.data(), W0.data(), rs.data(), bo.data(), A1.data(), A0.data(), asc, Sq, n_act, F, ys.data());
        gemv_affine_2bit_neon_add  (W1.data(), W0.data(), rs.data(), bo.data(), A1.data(), A0.data(), asc, Sq, n_act, F, yn.data());
        for (int m = 0; m < n_act; ++m) max_d = max(max_d, fabsf(ys[m] - yn[m]));
#endif
        return {diffs, max_d};
    }

    LivePlanResult plan_live(int frame_idx, int goal_idx, int hw_threads, bool inject_noise, uint32_t seed) const {
        LivePlanResult out;
        constexpr int P = 256, H = LivePlanResult::H, ITERS = 3, ELITE = 32;
        const int prev_i = max(0, frame_idx - 1);

        uint64_t zp0[4], zc0[4];
        memcpy(zp0, &codes_te[static_cast<size_t>(prev_i) * 4], 32);
        memcpy(zc0, &codes_te[static_cast<size_t>(frame_idx) * 4], 32);
        const uint64_t* z_goal = &codes_te[static_cast<size_t>(goal_idx) * 4];

        mt19937 rng(seed);
        if (inject_noise) {
            uniform_real_distribution<float> u01(0.0f, 1.0f);
            for (int t = 0; t < T; ++t) {
                if (u01(rng) < 0.10f) {
                    const uint64_t shift = static_cast<uint64_t>((t & 31) << 1);
                    const uint64_t ns = (u01(rng) < 0.65f) ? 3ULL : static_cast<uint64_t>(rng() & 3ULL);
                    zc0[t >> 5] = (zc0[t >> 5] & ~(3ULL << shift)) | (ns << shift);
                }
            }
        }

        // 1) Open-loop rollout with dataset actions (H=1..6)
        const int F = num_rows * 64;
        vector<float> h_act(F), u_hat(n_act);
        vector<uint64_t> A1(F >> 6), A0(F >> 6);
        uint64_t zp[4], zc[4], zn[4];
        memcpy(zp, zp0, 32); memcpy(zc, zc0, 32);
        memcpy(u_hat.data(), &u_te[static_cast<size_t>(frame_idx) * n_act], static_cast<size_t>(n_act) * sizeof(float));
        out.ol_pred[0] = decode_probe_6d(zc);
        out.ol_dtopo[0] = d_topo_fast(zc, &codes_te[static_cast<size_t>(frame_idx) * 4]);
        for (int h = 1; h <= H; ++h) {
            const int ai = min(n_test - 1, frame_idx + h - 1);
            const int gi = min(n_test - 1, frame_idx + h);
            step_world_model(zp, zc, act_te[2 * ai], act_te[2 * ai + 1], u_hat.data(), zn, h_act.data(), A1.data(), A0.data());
            memcpy(zp, zc, 32); memcpy(zc, zn, 32);
            out.ol_pred[h] = decode_probe_6d(zc);
            out.ol_dtopo[h] = d_topo_fast(zc, &codes_te[static_cast<size_t>(gi) * 4]);
        }

        // 2) Live 4,608-step NEON CEM planner
        float mu[H][2], sigma[H][2];
        const float ag0_x = clamp(states_te[static_cast<size_t>(frame_idx) * 5 + 0] / 512.0f, 0.05f, 0.95f);
        const float ag0_y = clamp(states_te[static_cast<size_t>(frame_idx) * 5 + 1] / 512.0f, 0.05f, 0.95f);
        for (int h = 0; h < H; ++h) { mu[h][0] = ag0_x; mu[h][1] = ag0_y; sigma[h][0] = 0.16f; sigma[h][1] = 0.16f; }

        normal_distribution<float> nd(0.0f, 1.0f);
        vector<float> seqs(static_cast<size_t>(P) * H * 2), costs(P);
        vector<int> ord(P); iota(ord.begin(), ord.end(), 0);
        double total_ms = 0.0;

        for (int it = 0; it < ITERS; ++it) {
            for (int p = 0; p < P; ++p) {
                for (int h = 0; h < H; ++h) {
                    seqs[(static_cast<size_t>(p) * H + h) * 2 + 0] = clamp(mu[h][0] + sigma[h][0] * nd(rng), 0.03f, 0.97f);
                    seqs[(static_cast<size_t>(p) * H + h) * 2 + 1] = clamp(mu[h][1] + sigma[h][1] * nd(rng), 0.03f, 0.97f);
                }
            }
            total_ms += rollout_cem_batch(zp0, zc0, &u_te[static_cast<size_t>(frame_idx) * n_act], z_goal, seqs.data(), P, H, hw_threads, costs.data());
            partial_sort(ord.begin(), ord.begin() + ELITE, ord.end(), [&](int a, int b) { return costs[a] < costs[b]; });
            for (int h = 0; h < H; ++h) {
                float sx = 0, sy = 0;
                for (int e = 0; e < ELITE; ++e) {
                    sx += seqs[(static_cast<size_t>(ord[e]) * H + h) * 2 + 0];
                    sy += seqs[(static_cast<size_t>(ord[e]) * H + h) * 2 + 1];
                }
                mu[h][0] = sx / ELITE; mu[h][1] = sy / ELITE;
                float vx = 0, vy = 0;
                for (int e = 0; e < ELITE; ++e) {
                    const float dx = seqs[(static_cast<size_t>(ord[e]) * H + h) * 2 + 0] - mu[h][0];
                    const float dy = seqs[(static_cast<size_t>(ord[e]) * H + h) * 2 + 1] - mu[h][1];
                    vx += dx * dx; vy += dy * dy;
                }
                sigma[h][0] = clamp(sqrtf(vx / ELITE), 0.02f, 0.25f);
                sigma[h][1] = clamp(sqrtf(vy / ELITE), 0.02f, 0.25f);
            }
        }
        out.cem_ms = total_ms;
        out.cmd_x = mu[0][0] * 512.0f;
        out.cmd_y = mu[0][1] * 512.0f;
        out.best_cost = costs[ord[0]];

        // 3) Replay top N_VIS_ELITES: store clean H=6 endpoint cloud + mean CEM action path
        for (int e = 0; e < LivePlanResult::N_VIS_ELITES; ++e) {
            const int pid = ord[e];
            memcpy(zp, zp0, 32); memcpy(zc, zc0, 32);
            memcpy(u_hat.data(), &u_te[static_cast<size_t>(frame_idx) * n_act], static_cast<size_t>(n_act) * sizeof(float));
            for (int h = 1; h <= H; ++h) {
                const float ax = seqs[(static_cast<size_t>(pid) * H + (h - 1)) * 2 + 0];
                const float ay = seqs[(static_cast<size_t>(pid) * H + (h - 1)) * 2 + 1];
                step_world_model(zp, zc, ax, ay, u_hat.data(), zn, h_act.data(), A1.data(), A0.data());
                memcpy(zp, zc, 32); memcpy(zc, zn, 32);
            }
            const auto y_end = decode_probe_6d(zc);
            out.elite_end_xy[e] = {y_end[0], y_end[1]};
            if (e == 0) out.best_final_pred = y_end;
        }

        // Smooth planned trajectory from CEM mean actions mu[0..H-1]
        out.best_agent_xy[0] = {states_te[static_cast<size_t>(frame_idx) * 5 + 0],
                                states_te[static_cast<size_t>(frame_idx) * 5 + 1]};
        for (int h = 0; h < H; ++h) {
            out.best_agent_xy[h + 1] = {mu[h][0] * 512.0f, mu[h][1] * 512.0f};
        }
        return out;
    }
};

// ============================================================================
// 6. CAPA UNIFICADA SDL3 / SDL2 + FUENTE BITMAP 5x7 ESCALABLE HIGH-DPI
// ============================================================================
struct RGBA { uint8_t r, g, b, a; };

inline bool gfx_init() {
#if USE_SDL3
    return SDL_Init(SDL_INIT_VIDEO);
#else
    return SDL_Init(SDL_INIT_VIDEO) == 0;
#endif
}

inline bool gfx_create_window_and_renderer(const char* title, int w, int h, SDL_Window*& win, SDL_Renderer*& ren) {
#if USE_SDL3
    return SDL_CreateWindowAndRenderer(title, w, h, SDL_WINDOW_RESIZABLE, &win, &ren);
#else
    win = SDL_CreateWindow(title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, w, h, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE);
    if (!win) return false;
    ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren) ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_SOFTWARE);
    return ren != nullptr;
#endif
}

inline void gfx_output_size(SDL_Renderer* ren, int& w, int& h) {
#if USE_SDL3
    SDL_GetCurrentRenderOutputSize(ren, &w, &h);
#else
    SDL_GetRendererOutputSize(ren, &w, &h);
#endif
}

inline void gfx_color(SDL_Renderer* ren, RGBA c) {
    SDL_SetRenderDrawColor(ren, c.r, c.g, c.b, c.a);
}

inline void gfx_fill_rect(SDL_Renderer* ren, float x, float y, float w, float h, RGBA c) {
    gfx_color(ren, c);
#if USE_SDL3
    SDL_FRect r{x, y, w, h};
    SDL_RenderFillRect(ren, &r);
#else
    SDL_Rect r{static_cast<int>(lroundf(x)), static_cast<int>(lroundf(y)), static_cast<int>(lroundf(w)), static_cast<int>(lroundf(h))};
    SDL_RenderFillRect(ren, &r);
#endif
}

inline void gfx_rect(SDL_Renderer* ren, float x, float y, float w, float h, RGBA c) {
    gfx_color(ren, c);
#if USE_SDL3
    SDL_FRect r{x, y, w, h};
    SDL_RenderRect(ren, &r);
#else
    SDL_Rect r{static_cast<int>(lroundf(x)), static_cast<int>(lroundf(y)), static_cast<int>(lroundf(w)), static_cast<int>(lroundf(h))};
    SDL_RenderDrawRect(ren, &r);
#endif
}

inline void gfx_line(SDL_Renderer* ren, float x1, float y1, float x2, float y2, RGBA c) {
    gfx_color(ren, c);
#if USE_SDL3
    SDL_RenderLine(ren, x1, y1, x2, y2);
#else
    SDL_RenderDrawLine(ren, static_cast<int>(lroundf(x1)), static_cast<int>(lroundf(y1)),
                       static_cast<int>(lroundf(x2)), static_cast<int>(lroundf(y2)));
#endif
}

inline void gfx_thick_line(SDL_Renderer* ren, float x1, float y1, float x2, float y2, float thickness, RGBA c) {
    const float dx = x2 - x1, dy = y2 - y1;
    const float len = hypotf(dx, dy);
    if (len < 0.5f) return;
    const float nx = -dy / len, ny = dx / len;
    const int half = max(0, static_cast<int>(lroundf(thickness * 0.5f)));
    for (int o = -half; o <= half; ++o) {
        const float off = static_cast<float>(o) * 0.85f;
        gfx_line(ren, x1 + nx * off, y1 + ny * off, x2 + nx * off, y2 + ny * off, c);
    }
}

inline void gfx_dashed_line(SDL_Renderer* ren, float x1, float y1, float x2, float y2, float dash_px, float thick, RGBA c) {
    const float dx = x2 - x1, dy = y2 - y1;
    const float len = hypotf(dx, dy);
    if (len < 1.0f) return;
    const int segs = max(1, static_cast<int>(len / dash_px));
    for (int i = 0; i < segs; i += 2) {
        const float t0 = static_cast<float>(i) / segs;
        const float t1 = min(1.0f, static_cast<float>(i + 1) / segs);
        gfx_thick_line(ren, x1 + dx * t0, y1 + dy * t0, x1 + dx * t1, y1 + dy * t1, thick, c);
    }
}

inline void gfx_circle(SDL_Renderer* ren, float cx, float cy, float rad, RGBA c, bool filled, float ring_thick = 2.0f) {
    if (filled) {
        const int r_i = static_cast<int>(lroundf(rad));
        for (int dy = -r_i; dy <= r_i; ++dy) {
            const float dx = sqrtf(max(0.0f, rad * rad - static_cast<float>(dy * dy)));
            gfx_line(ren, cx - dx, cy + dy, cx + dx, cy + dy, c);
        }
    } else {
        constexpr int SEG = 36;
        for (int i = 0; i < SEG; ++i) {
            const float a0 = 6.2831853f * i / SEG, a1 = 6.2831853f * (i + 1) / SEG;
            gfx_thick_line(ren, cx + rad * cosf(a0), cy + rad * sinf(a0), cx + rad * cosf(a1), cy + rad * sinf(a1), ring_thick, c);
        }
    }
}

inline void gfx_arrow(SDL_Renderer* ren, float x1, float y1, float x2, float y2, float thick, float head, RGBA c) {
    gfx_thick_line(ren, x1, y1, x2, y2, thick, c);
    const float ang = atan2f(y2 - y1, x2 - x1);
    gfx_thick_line(ren, x2, y2, x2 - head * cosf(ang - 0.45f), y2 - head * sinf(ang - 0.45f), thick, c);
    gfx_thick_line(ren, x2, y2, x2 - head * cosf(ang + 0.45f), y2 - head * sinf(ang + 0.45f), thick, c);
}

inline void gfx_tblock(SDL_Renderer* ren, float cx, float cy, float theta, float scale, RGBA c, bool dashed) {
    const float cs = cosf(theta), sn = sinf(theta);
    auto rot = [&](float lx, float ly) -> pair<float, float> {
        return {cx + (lx * cs - ly * sn) * scale, cy + (lx * sn + ly * cs) * scale};
    };
    auto pL = rot(-28.0f, -12.0f), pR = rot(28.0f, -12.0f);
    auto pM = rot(0.0f, -12.0f),   pB = rot(0.0f, 32.0f);
    if (dashed) {
        const float th = max(2.0f, 3.2f * scale);
        gfx_dashed_line(ren, pL.first, pL.second, pR.first, pR.second, 7.0f * scale, th, c);
        gfx_dashed_line(ren, pM.first, pM.second, pB.first, pB.second, 7.0f * scale, th, c);
        gfx_circle(ren, cx, cy, max(4.0f, 5.0f * scale), c, false, max(1.5f, 1.5f * scale));
    } else {
        const float th = max(4.0f, 8.0f * scale);
        gfx_thick_line(ren, pL.first, pL.second, pR.first, pR.second, th, c);
        gfx_thick_line(ren, pM.first, pM.second, pB.first, pB.second, th, c);
        gfx_circle(ren, cx, cy, max(3.0f, 4.0f * scale), {255, 255, 255, 230}, true);
    }
}

inline bool gfx_save_bmp(SDL_Renderer* ren, const string& path) {
#if USE_SDL3
    SDL_Surface* surf = SDL_RenderReadPixels(ren, nullptr);
    if (!surf) return false;
    bool ok = SDL_SaveBMP(surf, path.c_str());
    SDL_DestroySurface(surf);
    return ok;
#else
    int w = 0, h = 0;
    SDL_GetRendererOutputSize(ren, &w, &h);
    if (w <= 0 || h <= 0) return false;
    SDL_Surface* surf = SDL_CreateRGBSurfaceWithFormat(0, w, h, 32, SDL_PIXELFORMAT_ARGB8888);
    if (!surf) return false;
    bool ok = (SDL_RenderReadPixels(ren, nullptr, SDL_PIXELFORMAT_ARGB8888, surf->pixels, surf->pitch) == 0)
           && (SDL_SaveBMP(surf, path.c_str()) == 0);
    SDL_FreeSurface(surf);
    return ok;
#endif
}

inline array<uint8_t, 7> glyph_5x7(char ch) noexcept {
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    switch (ch) {
        case 'A': return {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
        case 'B': return {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
        case 'C': return {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
        case 'D': return {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C};
        case 'E': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
        case 'F': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
        case 'G': return {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F};
        case 'H': return {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
        case 'I': return {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E};
        case 'J': return {0x07,0x02,0x02,0x02,0x12,0x12,0x0C};
        case 'K': return {0x11,0x12,0x14,0x18,0x14,0x12,0x11};
        case 'L': return {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
        case 'M': return {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
        case 'N': return {0x11,0x19,0x15,0x13,0x11,0x11,0x11};
        case 'O': return {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
        case 'P': return {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
        case 'Q': return {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D};
        case 'R': return {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
        case 'S': return {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E};
        case 'T': return {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
        case 'U': return {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
        case 'V': return {0x11,0x11,0x11,0x11,0x11,0x0A,0x04};
        case 'W': return {0x11,0x11,0x11,0x15,0x15,0x1B,0x11};
        case 'X': return {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
        case 'Y': return {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
        case 'Z': return {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F};
        case '0': return {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E};
        case '1': return {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
        case '2': return {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F};
        case '3': return {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E};
        case '4': return {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
        case '5': return {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
        case '6': return {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
        case '7': return {0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
        case '8': return {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
        case '9': return {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};
        case '.': return {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C};
        case ',': return {0x00,0x00,0x00,0x00,0x00,0x04,0x08};
        case ':': return {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00};
        case '-': return {0x00,0x00,0x00,0x1F,0x00,0x00,0x00};
        case '+': return {0x00,0x04,0x04,0x1F,0x04,0x04,0x00};
        case '=': return {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00};
        case '/': return {0x01,0x02,0x02,0x04,0x08,0x08,0x10};
        case '%': return {0x19,0x19,0x02,0x04,0x08,0x13,0x13};
        case '#': return {0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00};
        case '(': return {0x02,0x04,0x08,0x08,0x08,0x04,0x02};
        case ')': return {0x08,0x04,0x02,0x02,0x02,0x04,0x08};
        case '[': return {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E};
        case ']': return {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E};
        case '|': return {0x04,0x04,0x04,0x04,0x04,0x04,0x04};
        case '!': return {0x04,0x04,0x04,0x04,0x04,0x00,0x04};
        case '_': return {0x00,0x00,0x00,0x00,0x00,0x00,0x1F};
        default:  return {0x00,0x00,0x00,0x00,0x00,0x00,0x00};
    }
}

inline void gfx_text(SDL_Renderer* ren, float x, float y, int scale, RGBA c, const string& text) {
    float cx = x;
    for (char ch : text) {
        const auto rows = glyph_5x7(ch);
        for (int r = 0; r < 7; ++r) {
            const uint8_t bits = rows[r];
            for (int col = 0; col < 5; ++col) {
                if (bits & (1u << (4 - col))) {
                    gfx_fill_rect(ren, cx + static_cast<float>(col * scale), y + static_cast<float>(r * scale),
                                  static_cast<float>(scale), static_cast<float>(scale), c);
                }
            }
        }
        cx += static_cast<float>(6 * scale);
    }
}

inline int fit_text_scale(const string& txt, float max_w, int desired) noexcept {
    int s = desired;
    while (s > 1 && static_cast<float>(txt.size() * 6 * s) > max_w) --s;
    return max(1, s);
}

struct Button {
    float x = 0, y = 0, w = 0, h = 0;
    string label;
    bool active = false;
    bool hit(float px, float py) const noexcept { return px >= x && px <= x + w && py >= y && py <= y + h; }
};

// ============================================================================
// 7. MAIN: LOOP INTERACTIVO HIGH-DPI (SAMSUNG GALAXY Z FOLD 8 / DESKTOP)
// ============================================================================
int main(int argc, char* argv[]) {
    MobileJEPA jm;
    vector<string> paths;
    if (argc > 1) paths.push_back(argv[1]);
    paths.push_back("bsh_jepa_v7_mobile.bin");
    paths.push_back("/sdcard/Download/bsh_jepa_v7_mobile.bin");
    paths.push_back("/storage/emulated/0/Download/bsh_jepa_v7_mobile.bin");
    for (const auto& p : paths) if (jm.load_binary(p)) break;
    if (!jm.loaded_real) jm.init_synthetic();

    const int hw_threads = max(1, static_cast<int>(thread::hardware_concurrency()));
    const auto [parity_diffs, gemv_max_diff] = jm.verify_parity();

    if (!gfx_init()) {
        cerr << "[ERROR] SDL_Init fallo: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_Window* win = nullptr;
    SDL_Renderer* ren = nullptr;
    if (!gfx_create_window_and_renderer("BSH-JEPA v1.5 | 34.5 KB Sub-Byte ARM NEON", 1280, 800, win, ren)) {
        cerr << "[ERROR] No se pudo crear ventana/renderer SDL: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }
    SDL_SetRenderDrawBlendMode(ren, SDL_BLENDMODE_BLEND);

    int ep_pos = 0;
    int step_in_ep = jm.episodes.empty() ? 2 : jm.episodes[0].best_step;
    int custom_goal_idx = -1;
    bool playing = false;
    bool inject_noise = false;
    uint32_t plan_seed = 42;
    int save_flash_frames = 0;

    auto current_indices = [&]() -> pair<int, int> {
        const auto& sp = jm.episodes[ep_pos];
        const int cur = sp.start_idx + clamp(step_in_ep, 1, max(1, sp.length - 9));
        // Look 8 steps ahead for goal G so current T-block and Goal G are clearly separated
        const int g   = (custom_goal_idx >= 0) ? custom_goal_idx : min(sp.start_idx + sp.length - 1, cur + 8);
        return {cur, g};
    };

    auto [cur_i0, goal_i0] = current_indices();
    LivePlanResult plan = jm.plan_live(cur_i0, goal_i0, hw_threads, inject_noise, plan_seed++);

    auto last_anim = chrono::steady_clock::now();
    bool running = true;

    while (running) {
        int win_w = 1280, win_h = 800;
        gfx_output_size(ren, win_w, win_h);
        const bool landscape = (win_w >= win_h);

        // Dynamic High-DPI UI scale (Fold 8 unfolded ~1800px short side -> ui_scale ~ 2.2)
        const float ui_scale = clamp(static_cast<float>(min(win_w, win_h)) / 820.0f, 1.0f, 2.6f);
        const float pad = 16.0f * ui_scale;
        const float hdr_h = 38.0f * ui_scale;

        float arena_x, arena_y, arena_sz, hud_x, hud_y, hud_w, hud_h;
        if (landscape) {
            arena_sz = min(static_cast<float>(win_h) - hdr_h - 2.0f * pad, static_cast<float>(win_w) * 0.54f);
            arena_x = pad;
            arena_y = hdr_h + (static_cast<float>(win_h) - hdr_h - arena_sz) * 0.5f;
            hud_x = arena_x + arena_sz + pad;
            hud_y = hdr_h + pad;
            hud_w = static_cast<float>(win_w) - hud_x - pad;
            hud_h = static_cast<float>(win_h) - hud_y - pad;
        } else {
            arena_sz = min(static_cast<float>(win_w) - 2.0f * pad, (static_cast<float>(win_h) - hdr_h) * 0.52f);
            arena_x = (static_cast<float>(win_w) - arena_sz) * 0.5f;
            arena_y = hdr_h + pad * 0.6f;
            hud_x = pad;
            hud_y = arena_y + arena_sz + pad * 0.8f;
            hud_w = static_cast<float>(win_w) - 2.0f * pad;
            hud_h = static_cast<float>(win_h) - hud_y - pad;
        }

        const float btn_gap = 8.0f * ui_scale;
        const float btn_h = clamp(hud_h * 0.105f, 36.0f * ui_scale, 58.0f * ui_scale);
        const float btn_w = (hud_w - 2.0f * (10.0f * ui_scale) - btn_gap) * 0.5f;
        const float btn_x0 = hud_x + 10.0f * ui_scale;
        const float btn_y0 = hud_y + hud_h - 3.0f * btn_h - 2.0f * btn_gap - 10.0f * ui_scale;
        array<Button, 6> btns = {{
            {btn_x0,               btn_y0,                       btn_w, btn_h, "PREV EP", false},
            {btn_x0 + btn_w + btn_gap, btn_y0,                   btn_w, btn_h, "NEXT EP", false},
            {btn_x0,               btn_y0 + btn_h + btn_gap,     btn_w, btn_h, playing ? "PAUSE" : "PLAY", playing},
            {btn_x0 + btn_w + btn_gap, btn_y0 + btn_h + btn_gap, btn_w, btn_h, "REPLAN CEM", false},
            {btn_x0,               btn_y0 + 2*(btn_h + btn_gap), btn_w, btn_h, inject_noise ? "NOISE: 10%" : "NOISE: OFF", inject_noise},
            {btn_x0 + btn_w + btn_gap, btn_y0 + 2*(btn_h + btn_gap), btn_w, btn_h, "SAVE BMP", false},
        }};

        auto handle_tap = [&](float tx, float ty) {
            if (btns[0].hit(tx, ty)) {
                ep_pos = (ep_pos - 1 + static_cast<int>(jm.episodes.size())) % static_cast<int>(jm.episodes.size());
                step_in_ep = jm.episodes[ep_pos].best_step; custom_goal_idx = -1;
                auto [ci, gi] = current_indices();
                plan = jm.plan_live(ci, gi, hw_threads, inject_noise, plan_seed++);
            } else if (btns[1].hit(tx, ty)) {
                ep_pos = (ep_pos + 1) % static_cast<int>(jm.episodes.size());
                step_in_ep = jm.episodes[ep_pos].best_step; custom_goal_idx = -1;
                auto [ci, gi] = current_indices();
                plan = jm.plan_live(ci, gi, hw_threads, inject_noise, plan_seed++);
            } else if (btns[2].hit(tx, ty)) {
                playing = !playing;
            } else if (btns[3].hit(tx, ty)) {
                auto [ci, gi] = current_indices();
                plan = jm.plan_live(ci, gi, hw_threads, inject_noise, plan_seed++);
            } else if (btns[4].hit(tx, ty)) {
                inject_noise = !inject_noise;
                auto [ci, gi] = current_indices();
                plan = jm.plan_live(ci, gi, hw_threads, inject_noise, plan_seed++);
            } else if (btns[5].hit(tx, ty)) {
                const int ep_id = jm.episodes[ep_pos].ep_id;
                string fname = "/sdcard/Download/bsh_jepa_v1_5_ep" + to_string(ep_id) + ".bmp";
                bool ok = gfx_save_bmp(ren, fname);
                if (!ok) {
                    fname = "bsh_jepa_v1_5_ep" + to_string(ep_id) + ".bmp";
                    ok = gfx_save_bmp(ren, fname);
                }
                if (ok) save_flash_frames = 45;
            } else if (tx >= arena_x && tx <= arena_x + arena_sz && ty >= arena_y && ty <= arena_y + arena_sz) {
                const float gx = (tx - arena_x) / arena_sz * 512.0f;
                const float gy = (ty - arena_y) / arena_sz * 512.0f;
                int best_i = 0; float best_d2 = 1e30f;
                for (int i = 0; i < jm.n_test; ++i) {
                    const float dx = jm.states_te[static_cast<size_t>(i) * 5 + 2] - gx;
                    const float dy = jm.states_te[static_cast<size_t>(i) * 5 + 3] - gy;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) { best_d2 = d2; best_i = i; }
                }
                custom_goal_idx = best_i;
                auto [ci, gi] = current_indices();
                plan = jm.plan_live(ci, gi, hw_threads, inject_noise, plan_seed++);
            }
        };

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
#if USE_SDL3
            if (ev.type == SDL_EVENT_QUIT) running = false;
            else if (ev.type == SDL_EVENT_FINGER_DOWN) {
                handle_tap(ev.tfinger.x * static_cast<float>(win_w), ev.tfinger.y * static_cast<float>(win_h));
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN && ev.button.which != SDL_TOUCH_MOUSEID) {
                handle_tap(ev.button.x, ev.button.y);
            } else if (ev.type == SDL_EVENT_KEY_DOWN) {
                if (ev.key.key == SDLK_ESCAPE) running = false;
                else if (ev.key.key == SDLK_LEFT)  handle_tap(btns[0].x + 5, btns[0].y + 5);
                else if (ev.key.key == SDLK_RIGHT) handle_tap(btns[1].x + 5, btns[1].y + 5);
                else if (ev.key.key == SDLK_SPACE) handle_tap(btns[2].x + 5, btns[2].y + 5);
                else if (ev.key.key == SDLK_C)     handle_tap(btns[3].x + 5, btns[3].y + 5);
                else if (ev.key.key == SDLK_N)     handle_tap(btns[4].x + 5, btns[4].y + 5);
                else if (ev.key.key == SDLK_S)     handle_tap(btns[5].x + 5, btns[5].y + 5);
            }
#else
            if (ev.type == SDL_QUIT) running = false;
            else if (ev.type == SDL_FINGERDOWN) {
                handle_tap(ev.tfinger.x * static_cast<float>(win_w), ev.tfinger.y * static_cast<float>(win_h));
            } else if (ev.type == SDL_MOUSEBUTTONDOWN && ev.button.which != SDL_TOUCH_MOUSEID) {
                handle_tap(static_cast<float>(ev.button.x), static_cast<float>(ev.button.y));
            } else if (ev.type == SDL_KEYDOWN) {
                const SDL_Keycode sym = ev.key.keysym.sym;
                if (sym == SDLK_ESCAPE) running = false;
                else if (sym == SDLK_LEFT)  handle_tap(btns[0].x + 5, btns[0].y + 5);
                else if (sym == SDLK_RIGHT) handle_tap(btns[1].x + 5, btns[1].y + 5);
                else if (sym == SDLK_SPACE) handle_tap(btns[2].x + 5, btns[2].y + 5);
                else if (sym == SDLK_c)     handle_tap(btns[3].x + 5, btns[3].y + 5);
                else if (sym == SDLK_n)     handle_tap(btns[4].x + 5, btns[4].y + 5);
                else if (sym == SDLK_s)     handle_tap(btns[5].x + 5, btns[5].y + 5);
            }
#endif
        }

        if (playing) {
            const auto now = chrono::steady_clock::now();
            if (chrono::duration<double, milli>(now - last_anim).count() >= 220.0) {
                last_anim = now;
                const auto& sp = jm.episodes[ep_pos];
                step_in_ep++;
                if (step_in_ep > max(2, sp.length - 9)) step_in_ep = 2;
                auto [ci, gi] = current_indices();
                plan = jm.plan_live(ci, gi, hw_threads, inject_noise, plan_seed++);
            }
        }

        auto [cur_i, goal_i] = current_indices();
        const float* st_cur  = &jm.states_te[static_cast<size_t>(cur_i) * 5];
        const float* st_goal = &jm.states_te[static_cast<size_t>(goal_i) * 5];
        const float* st_h6   = &jm.states_te[static_cast<size_t>(min(jm.n_test - 1, cur_i + 6)) * 5];
        auto to_sx = [&](float px) -> float { return arena_x + (px / 512.0f) * arena_sz; };
        auto to_sy = [&](float py) -> float { return arena_y + (py / 512.0f) * arena_sz; };
        const float t_scale = arena_sz / 512.0f;

        // ---- RENDER ----
        gfx_color(ren, {13, 19, 26, 255});
        SDL_RenderClear(ren);

        // Top header bar (crisp High-DPI)
        gfx_fill_rect(ren, 0, 0, static_cast<float>(win_w), hdr_h, {21, 31, 43, 255});
        gfx_thick_line(ren, 0, hdr_h, static_cast<float>(win_w), hdr_h, 2.0f * ui_scale, {46, 138, 92, 255});
        const string title_str = "BSH-JEPA V1.5 | 34.5 KB | C++20 ARM NEON";
        const int hdr_sc = fit_text_scale(title_str, static_cast<float>(win_w) - 2.0f * pad, max(2, static_cast<int>(lroundf(2.0f * ui_scale))));
        gfx_text(ren, pad, (hdr_h - static_cast<float>(7 * hdr_sc)) * 0.5f, hdr_sc, {236, 244, 250, 255}, title_str);

        // Arena canvas + clean 8x8 grid
        gfx_fill_rect(ren, arena_x, arena_y, arena_sz, arena_sz, {18, 26, 35, 255});
        for (int g = 1; g < 8; ++g) {
            const float o = arena_sz * (static_cast<float>(g) / 8.0f);
            gfx_line(ren, arena_x + o, arena_y, arena_x + o, arena_y + arena_sz, {30, 42, 55, 255});
            gfx_line(ren, arena_x, arena_y + o, arena_x + arena_sz, arena_y + o, {30, 42, 55, 255});
        }
        gfx_rect(ren, arena_x, arena_y, arena_sz, arena_sz, {68, 114, 152, 255});

        // 1) Clean CEM Elite Convergence Basin (24 translucent endpoint dots — NO tangled spiderweb!)
        for (int e = 0; e < LivePlanResult::N_VIS_ELITES; ++e) {
            const float ex = to_sx(plan.elite_end_xy[e][0]);
            const float ey = to_sy(plan.elite_end_xy[e][1]);
            gfx_circle(ren, ex, ey, max(4.0f, 5.5f * t_scale), {46, 204, 113, 60}, true);
            gfx_circle(ren, ex, ey, max(4.0f, 5.5f * t_scale), {88, 214, 141, 130}, false, 1.2f);
        }

        // 2) Clean CEM Planned Mean Action Path (emerald dashed curve)
        for (int h = 0; h < LivePlanResult::H; ++h) {
            gfx_dashed_line(ren,
                            to_sx(plan.best_agent_xy[h][0]), to_sy(plan.best_agent_xy[h][1]),
                            to_sx(plan.best_agent_xy[h+1][0]), to_sy(plan.best_agent_xy[h+1][1]),
                            9.0f * t_scale, max(2.0f, 2.2f * t_scale), {88, 214, 141, 195});
        }

        // 3) Ground-Truth Agent Path (solid blue, H=0..6) vs 32-Byte Imagined H=6 Endpoint
        for (int h = 0; h < LivePlanResult::H; ++h) {
            const int i0 = min(jm.n_test - 1, cur_i + h);
            const int i1 = min(jm.n_test - 1, cur_i + h + 1);
            gfx_thick_line(ren,
                           to_sx(jm.states_te[5*i0]), to_sy(jm.states_te[5*i0+1]),
                           to_sx(jm.states_te[5*i1]), to_sy(jm.states_te[5*i1+1]),
                           max(2.5f, 3.0f * t_scale), {52, 152, 219, 235});
            gfx_circle(ren, to_sx(jm.states_te[5*i1]), to_sy(jm.states_te[5*i1+1]),
                       max(2.5f, 3.2f * t_scale), {120, 195, 245, 230}, true);
        }

        // 4) Goal T-block (gold + halo ring), Real T-block (emerald), Imagined H=6 T-block (dashed cyan)
        const float gx_s = to_sx(st_goal[2]), gy_s = to_sy(st_goal[3]);
        gfx_circle(ren, gx_s, gy_s, 36.0f * t_scale, {241, 196, 15, 70}, false, max(1.5f, 2.0f * t_scale));
        gfx_tblock(ren, gx_s, gy_s, st_goal[4], t_scale, {241, 196, 15, 215}, false);
        gfx_text(ren, gx_s + 22.0f * t_scale, gy_s - 28.0f * t_scale, max(2, static_cast<int>(lroundf(1.5f * ui_scale))), {241, 196, 15, 255}, "GOAL");

        gfx_tblock(ren, to_sx(st_cur[2]), to_sy(st_cur[3]), st_cur[4], t_scale, {46, 204, 113, 255}, false);
        const float pred_ang = atan2f(plan.ol_pred[6][5], plan.ol_pred[6][4]);
        gfx_tblock(ren, to_sx(plan.ol_pred[6][2]), to_sy(plan.ol_pred[6][3]), pred_ang, t_scale, {115, 235, 210, 240}, true);

        // 5) Agent Real (solid blue dot) & 32-Byte Imagined H=6 Agent (cyan ring)
        const float ag_x = to_sx(st_cur[0]), ag_y = to_sy(st_cur[1]);
        gfx_circle(ren, ag_x, ag_y, max(8.0f, 11.0f * t_scale), {52, 152, 219, 255}, true);
        gfx_circle(ren, ag_x, ag_y, max(8.0f, 11.0f * t_scale), {235, 245, 255, 220}, false, max(1.5f, 2.0f * t_scale));
        gfx_circle(ren, to_sx(plan.ol_pred[6][0]), to_sy(plan.ol_pred[6][1]),
                   max(7.0f, 9.5f * t_scale), {133, 220, 245, 255}, false, max(2.0f, 2.5f * t_scale));

        // 6) Live CEM Command Arrow (bold coral red) vs Expert Action (white dashed)
        const float exp_x = jm.act_te[static_cast<size_t>(cur_i) * 2 + 0] * 512.0f;
        const float exp_y = jm.act_te[static_cast<size_t>(cur_i) * 2 + 1] * 512.0f;
        gfx_dashed_line(ren, ag_x, ag_y, to_sx(exp_x), to_sy(exp_y), 8.0f * t_scale, max(1.5f, 2.0f * t_scale), {220, 228, 235, 195});
        gfx_arrow(ren, ag_x, ag_y, to_sx(plan.cmd_x), to_sy(plan.cmd_y), max(3.0f, 4.0f * t_scale), max(10.0f, 14.0f * t_scale), {235, 78, 62, 255});

        // Clean top prompt + bottom visual legend inside arena
        const int leg_sc = max(2, static_cast<int>(lroundf(1.1f * ui_scale)));
        const float banner_h = static_cast<float>(7 * leg_sc) + 12.0f * ui_scale;
        gfx_fill_rect(ren, arena_x + 10.0f, arena_y + 10.0f, min(arena_sz - 20.0f, 290.0f * ui_scale), banner_h, {12, 18, 24, 215});
        gfx_text(ren, arena_x + 18.0f, arena_y + 10.0f + 6.0f * ui_scale, leg_sc, {180, 215, 235, 255}, "TAP ARENA TO MOVE GOAL");

        const float leg_h = static_cast<float>(7 * leg_sc * 2) + 20.0f * ui_scale;
        const float leg_y = arena_y + arena_sz - leg_h - 10.0f;
        gfx_fill_rect(ren, arena_x + 10.0f, leg_y, arena_sz - 20.0f, leg_h, {12, 18, 24, 220});
        gfx_rect(ren, arena_x + 10.0f, leg_y, arena_sz - 20.0f, leg_h, {44, 66, 86, 220});
        const int lsc_fit = fit_text_scale("BLUE:AGENT  GREEN:T-BLOCK  GOLD:GOAL", arena_sz - 40.0f, leg_sc);
        gfx_text(ren, arena_x + 20.0f, leg_y + 6.0f * ui_scale, lsc_fit, {185, 220, 240, 255}, "BLUE:AGENT  GREEN:T-BLOCK  GOLD:GOAL");
        gfx_text(ren, arena_x + 20.0f, leg_y + 12.0f * ui_scale + static_cast<float>(7 * lsc_fit), lsc_fit, {235, 130, 115, 255}, "RED:CEM CMD  CYAN:32B IMAGINED  DOTS:ELITES");

        // ---- HUD PANEL (CRISP HIGH-DPI TELEMETRY + READABLE BAR CHART) ----
        gfx_fill_rect(ren, hud_x, hud_y, hud_w, hud_h, {20, 29, 40, 255});
        gfx_rect(ren, hud_x, hud_y, hud_w, hud_h, {52, 78, 104, 255});

        auto fmt = [](double v, int prec = 1) {
            ostringstream oss; oss << fixed << setprecision(prec) << v; return oss.str();
        };

        const double hz = 1000.0 / max(0.05, plan.cem_ms);
        const float err_a6 = hypotf(st_h6[0] - plan.ol_pred[6][0], st_h6[1] - plan.ol_pred[6][1]);
        const float err_t6 = hypotf(st_h6[2] - plan.ol_pred[6][2], st_h6[3] - plan.ol_pred[6][3]);
        const float s3_pct = state3_fraction(&jm.codes_te[static_cast<size_t>(cur_i) * 4], jm.T);

        const array<pair<RGBA, string>, 6> hud_lines = {{
            {{88, 214, 141, 255},  string("SIMD: ") + (USE_ARM_NEON ? "ARM NEON 128B" : "SCALAR") + " | " + to_string(hw_threads) + "T"},
            {{220, 235, 245, 255}, "PARITY: " + to_string(parity_diffs) + " DIFFS | 2B=" + fmt(gemv_max_diff, 1)},
            {{241, 196, 15, 255},  "CEM: " + fmt(plan.cem_ms, 2) + " MS (" + fmt(hz, 1) + " HZ)"},
            {{175, 205, 225, 255}, "EP #" + to_string(jm.episodes[ep_pos].ep_id) + " | STEP " + to_string(step_in_ep) + " | S3=" + fmt(s3_pct, 1) + "%"},
            {{133, 215, 240, 255}, "H=6 ERR  A:" + fmt(err_a6, 1) + "PX  T:" + fmt(err_t6, 1) + "PX"},
            {{235, 115, 98, 255},  "CMD:(" + to_string(static_cast<int>(plan.cmd_x)) + "," + to_string(static_cast<int>(plan.cmd_y)) + ")  D_TOPO:" + to_string(plan.ol_dtopo[1])},
        }};

        int ts = max(2, static_cast<int>(lroundf(1.55f * ui_scale)));
        const float max_hud_tw = hud_w - 28.0f * ui_scale;
        for (const auto& [col, s] : hud_lines) ts = min(ts, fit_text_scale(s, max_hud_tw, ts));
        const float lh = static_cast<float>(7 * ts) + 9.0f * ui_scale;
        float ty = hud_y + 12.0f * ui_scale;
        const float tx = hud_x + 12.0f * ui_scale;

        for (const auto& [col, s] : hud_lines) {
            gfx_text(ren, tx, ty, ts, col, s);
            ty += lh;
        }
        ty += 4.0f * ui_scale;

        // Readable High-DPI Bar Chart of D_topo across H=1..6
        const float chart_w = hud_w - 24.0f * ui_scale;
        const float chart_h = btn_y0 - ty - 12.0f * ui_scale;
        if (chart_h >= 75.0f * ui_scale) {
            gfx_fill_rect(ren, tx, ty, chart_w, chart_h, {14, 21, 29, 255});
            gfx_rect(ren, tx, ty, chart_w, chart_h, {46, 68, 90, 255});
            const string ct = "D_TOPO DRIFT (H=1..6 / 252)";
            const int ct_sc = fit_text_scale(ct, chart_w - 16.0f * ui_scale, max(2, static_cast<int>(lroundf(1.15f * ui_scale))));
            gfx_text(ren, tx + 8.0f * ui_scale, ty + 7.0f * ui_scale, ct_sc, {165, 200, 220, 255}, ct);

            const int val_sc = max(2, static_cast<int>(lroundf(1.1f * ui_scale)));
            const float top_res = static_cast<float>(7 * ct_sc + 7 * val_sc) + 22.0f * ui_scale;
            const float bot_res = static_cast<float>(7 * val_sc) + 12.0f * ui_scale;
            const float max_bh = max(12.0f, chart_h - top_res - bot_res);
            const float bw = (chart_w - 24.0f * ui_scale) / 6.0f;
            const float bar_base = ty + chart_h - bot_res;

            int max_dt = 80;
            for (int h = 1; h <= 6; ++h) max_dt = max(max_dt, plan.ol_dtopo[h]);

            for (int h = 1; h <= 6; ++h) {
                const float frac = clamp(static_cast<float>(plan.ol_dtopo[h]) / static_cast<float>(max_dt), 0.08f, 1.0f);
                const float bh = frac * max_bh;
                const float bx = tx + 12.0f * ui_scale + static_cast<float>(h - 1) * bw;
                const float by = bar_base - bh;
                const float bar_pad = max(4.0f, bw * 0.14f);
                gfx_fill_rect(ren, bx + bar_pad, by, bw - 2.0f * bar_pad, bh, {46, 165, 110, 225});
                gfx_rect(ren, bx + bar_pad, by, bw - 2.0f * bar_pad, bh, {96, 220, 160, 225});

                const string vs = to_string(plan.ol_dtopo[h]);
                const float vw = static_cast<float>(vs.size() * 6 * val_sc);
                gfx_text(ren, bx + (bw - vw) * 0.5f, by - static_cast<float>(7 * val_sc) - 4.0f * ui_scale, val_sc, {220, 248, 232, 255}, vs);

                const string hs = "H" + to_string(h);
                const float hw = static_cast<float>(hs.size() * 6 * val_sc);
                gfx_text(ren, bx + (bw - hw) * 0.5f, bar_base + 5.0f * ui_scale, val_sc, {160, 190, 210, 255}, hs);
            }
        }

        // High-DPI Touch Buttons
        for (const auto& b : btns) {
            const RGBA bg = b.active ? RGBA{38, 128, 86, 255} : RGBA{34, 52, 72, 255};
            const RGBA bd = b.active ? RGBA{105, 225, 165, 255} : RGBA{82, 118, 154, 255};
            gfx_fill_rect(ren, b.x, b.y, b.w, b.h, bg);
            gfx_rect(ren, b.x, b.y, b.w, b.h, bd);
            const int bsc = fit_text_scale(b.label, b.w - 16.0f * ui_scale, max(2, static_cast<int>(lroundf(1.45f * ui_scale))));
            const float tw = static_cast<float>(b.label.size() * 6 * bsc);
            const float th = static_cast<float>(7 * bsc);
            gfx_text(ren, b.x + (b.w - tw) * 0.5f, b.y + (b.h - th) * 0.5f, bsc, {242, 248, 252, 255}, b.label);
        }

        if (save_flash_frames > 0) {
            save_flash_frames--;
            const float fh = 32.0f * ui_scale;
            gfx_fill_rect(ren, arena_x + 20.0f, arena_y + (arena_sz - fh) * 0.5f, arena_sz - 40.0f, fh, {28, 125, 76, 240});
            const int fsc = fit_text_scale("BMP SAVED TO DOWNLOAD!", arena_sz - 60.0f, max(2, static_cast<int>(lroundf(1.5f * ui_scale))));
            gfx_text(ren, arena_x + 36.0f, arena_y + (arena_sz - static_cast<float>(7 * fsc)) * 0.5f, fsc, {255, 255, 255, 255}, "BMP SAVED TO DOWNLOAD!");
        }

        SDL_RenderPresent(ren);
        SDL_Delay(16);
    }

    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
