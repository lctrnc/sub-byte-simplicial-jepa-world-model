// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 Andres Sebastian Pirolo (ORCID: 0009-0004-3899-1222)
// Licensed under the PolyForm Noncommercial License 1.0.0
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Concept DOI: https://doi.org/10.5281/zenodo.25432472
// Commercial licensing: lctrnc1@gmail.com | andrespirolo@gmail.com
//
// ============================================================================
// BSH v5.1 x NNS v3.0 x Exact Affine 2-Bit Bit-Serial GEMV — ARM NEON Edition
// Motor JEPA 100% Sub-Byte (34.5 KB) para Cxxdroid (Android ARM64 / ARMv7)
// Autor: Andres Sebastian Pirolo (ORCID: 0009-0004-3899-1222)
//
// Compilacion en Cxxdroid:
//   Funciona directo con Play (C++17 + std::thread).
//   Flags recomendados en Cxxdroid -> Settings -> Compiler flags:
//     -O3 -std=c++17 -pthread
//
// Archivo de pesos y episodios reales (exportado desde Colab v7):
//   Colocar "bsh_jepa_v7_mobile.bin" en la misma carpeta o en /sdcard/Download/
//   (Si no esta presente, corre en modo benchmark sintetico con identica arquitectura)
// ============================================================================

#include <algorithm>
#include <array>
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
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define USE_ARM_NEON 1
#else
#define USE_ARM_NEON 0
#endif

using namespace std;

// ============================================================================
// 1. ESTRUCTURAS Y CONSTANTES DE LA TRIADA SUB-BYTE
// ============================================================================
struct uvec4 {
    uint32_t x, y, z, w;
};

static constexpr uint32_t MASK30 = 0x3FFFFFFFu;
static constexpr uint32_t WALSH_MASKS[4] = {
    0x00000000u, 0x55555555u, 0x33333333u, 0x0F0F0F0Fu
};

static const int D_TOPO_LUT[4][4] = {
    {0, 2, 2, 1},
    {2, 0, 2, 1},
    {2, 2, 0, 1},
    {1, 1, 1, 0}
};

// ============================================================================
// 2. BSH v5.1 — TEOREMA 1 (SWAR 1-CYCLE ESCALAR + ARM NEON 128-BIT)
// ============================================================================
inline int d_topo_swar_scalar(const uint64_t* __restrict__ wa, const uint64_t* __restrict__ wb, int num_words = 4) {
    constexpr uint64_t M_EVEN = 0x5555555555555555ULL;
    int d = 0;
    for (int w = 0; w < num_words; ++w) {
        uint64_t a = wa[w], b = wb[w];
        uint64_t diff = a ^ b;
        uint64_t neq = (diff | (diff >> 1)) & M_EVEN;
        uint64_t is3_a = (a & (a >> 1)) & M_EVEN;
        uint64_t is3_b = (b & (b >> 1)) & M_EVEN;
        uint64_t both_v = (neq & ~(is3_a | is3_b)) << 1;
        d += __builtin_popcountll(neq | both_v);
    }
    return d;
}

#if USE_ARM_NEON
inline uint32_t neon_hsum_u8_16(uint8x16_t v) {
#if defined(__aarch64__)
    return (uint32_t)vaddlvq_u8(v);
#else
    uint16x8_t p16 = vpaddlq_u8(v);
    uint32x4_t p32 = vpaddlq_u16(p16);
    uint64x2_t p64 = vpaddlq_u32(p32);
    return (uint32_t)(vgetq_lane_u64(p64, 0) + vgetq_lane_u64(p64, 1));
#endif
}

inline int d_topo_swar_neon(const uint64_t* __restrict__ wa, const uint64_t* __restrict__ wb) {
    // Procesa los 256 bits completos (4 x uint64 = 32 bytes) en 2 registros NEON de 128 bits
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

    // Suma byte a byte sin overflow (max 8 + 8 = 16 <= 255) y reduccion final unica
    return (int)neon_hsum_u8_16(vaddq_u8(c0, c1));
}
#endif

inline int d_topo_fast(const uint64_t* __restrict__ wa, const uint64_t* __restrict__ wb) {
#if USE_ARM_NEON
    return d_topo_swar_neon(wa, wb);
#else
    return d_topo_swar_scalar(wa, wb, 4);
#endif
}

// ============================================================================
// 3. NNS v3.0 — FULL-RANK 64/64 (10 MOLS AG(2,GF(4)) + 6 MARGINALES)
//    Version Escalar + Version ARM NEON 128-bit (vcntq_u8 sobre 4 carriles)
// ============================================================================
inline int pop32(uint32_t v) { return __builtin_popcount(v); }

inline void eval_block_64_v3_scalar(uvec4 w, uvec4 x, int32_t* __restrict__ acc) {
    const uint32_t x0 = x.x, x1 = x.y, x2 = x.z, x3 = x.w & MASK30;
    for (int mw = 0; mw < 4; ++mw) {
        const uint32_t m = WALSH_MASKS[mw];
        const uint32_t w0 = w.x ^ m;
        const uint32_t w1 = w.y ^ m;
        const uint32_t w2 = w.z ^ m;
        const uint32_t w3 = (w.w ^ m) & MASK30;

        const int c00 = pop32(~(w0 ^ x0));
        const int c01 = pop32(~(w0 ^ x1));
        const int c02 = pop32(~(w0 ^ x2));
        const int c03 = pop32((~(w0 ^ x3)) & MASK30);

        const int c10 = pop32(~(w1 ^ x0));
        const int c11 = pop32(~(w1 ^ x1));
        const int c12 = pop32(~(w1 ^ x2));
        const int c13 = pop32((~(w1 ^ x3)) & MASK30);

        const int c20 = pop32(~(w2 ^ x0));
        const int c21 = pop32(~(w2 ^ x1));
        const int c22 = pop32(~(w2 ^ x2));
        const int c23 = pop32((~(w2 ^ x3)) & MASK30);

        const int c30 = pop32((~(w3 ^ x0)) & MASK30);
        const int c31 = pop32((~(w3 ^ x1)) & MASK30);
        const int c32 = pop32((~(w3 ^ x2)) & MASK30);
        const int c33 = pop32((~(w3 ^ x3)) & MASK30);

        int32_t* a = acc + (mw << 4);
        a[0]  += c00 + c11 + c22 + c33;
        a[1]  += c10 + c01 + c32 + c23;
        a[2]  += c20 + c31 + c02 + c13;
        a[3]  += c30 + c21 + c12 + c03;
        a[4]  += c00 + c21 + c32 + c13;
        a[5]  += c10 + c31 + c22 + c03;
        a[6]  += c20 + c01 + c12 + c33;
        a[7]  += c00 + c31 + c12 + c23;
        a[8]  += c10 + c21 + c02 + c33;
        a[9]  += c20 + c11 + c32 + c03;
        a[10] += c00 + c01 + c02 + c03;
        a[11] += c10 + c11 + c12 + c13;
        a[12] += c20 + c21 + c22 + c23;
        a[13] += c00 + c10 + c20 + c30;
        a[14] += c01 + c11 + c21 + c31;
        a[15] += c02 + c12 + c22 + c32;
    }
}

#if USE_ARM_NEON
inline uint32x4_t popcount_u32x4_neon(uint32x4_t v) {
    uint8x16_t b = vcntq_u8(vreinterpretq_u8_u32(v));
    return vpaddlq_u16(vpaddlq_u8(b));
}

inline void eval_block_64_v3_neon(uvec4 w, uvec4 x, int32_t* __restrict__ acc) {
    // 4 carriles de x en 1 registro NEON de 128 bits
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

        // Evalua las 4 columnas (j=0..3) en paralelo por fila i mediante XNOR + vcntq_u8
        uint32x4_t r0 = popcount_u32x4_neon(vandq_u32(vmvnq_u32(veorq_u32(bw0, vx)), vm_last));
        uint32x4_t r1 = popcount_u32x4_neon(vandq_u32(vmvnq_u32(veorq_u32(bw1, vx)), vm_last));
        uint32x4_t r2 = popcount_u32x4_neon(vandq_u32(vmvnq_u32(veorq_u32(bw2, vx)), vm_last));
        uint32x4_t r3 = popcount_u32x4_neon(vandq_u32(vmvnq_u32(veorq_u32(bw3, vx)), vm_all30));

        alignas(16) uint32_t c[16];
        vst1q_u32(c + 0,  r0);
        vst1q_u32(c + 4,  r1);
        vst1q_u32(c + 8,  r2);
        vst1q_u32(c + 12, r3);

        // Acumulacion vectorizada de los 16 canales (10 MOLS + 6 marginales)
        int32_t* a = acc + (mw << 4);
        a[0]  += (int32_t)(c[0]  + c[5]  + c[10] + c[15]);
        a[1]  += (int32_t)(c[4]  + c[1]  + c[14] + c[11]);
        a[2]  += (int32_t)(c[8]  + c[13] + c[2]  + c[7]);
        a[3]  += (int32_t)(c[12] + c[9]  + c[6]  + c[3]);
        a[4]  += (int32_t)(c[0]  + c[9]  + c[14] + c[7]);
        a[5]  += (int32_t)(c[4]  + c[13] + c[10] + c[3]);
        a[6]  += (int32_t)(c[8]  + c[1]  + c[6]  + c[15]);
        a[7]  += (int32_t)(c[0]  + c[13] + c[6]  + c[11]);
        a[8]  += (int32_t)(c[4]  + c[9]  + c[2]  + c[15]);
        a[9]  += (int32_t)(c[8]  + c[5]  + c[14] + c[3]);
        a[10] += (int32_t)(c[0]  + c[1]  + c[2]  + c[3]);
        a[11] += (int32_t)(c[4]  + c[5]  + c[6]  + c[7]);
        a[12] += (int32_t)(c[8]  + c[9]  + c[10] + c[11]);
        a[13] += (int32_t)(c[0]  + c[4]  + c[8]  + c[12]);
        a[14] += (int32_t)(c[1]  + c[5]  + c[9]  + c[13]);
        a[15] += (int32_t)(c[2]  + c[6]  + c[10] + c[14]);
    }
}
#endif

inline void eval_block_64_v3_fast(uvec4 w, uvec4 x, int32_t* __restrict__ acc) {
#if USE_ARM_NEON
    eval_block_64_v3_neon(w, x, acc);
#else
    eval_block_64_v3_scalar(w, x, acc);
#endif
}

// ============================================================================
// 4. EXACT AFFINE 2-BIT BIT-SERIAL GEMV (v2.0) — DEFERRED EPILOGUE WIDENING NEON
//    Identidad exacta: <w_r, a> = s_w[r] * s_a * (2 * <u_r, q>_UINT2 - 3 * S_q)
// ============================================================================
inline void quantize_relu_to_u2_planes(
    const float* __restrict__ h, int K,
    uint64_t* __restrict__ A1, uint64_t* __restrict__ A0,
    float& out_scale, int32_t& out_Sq
) {
    float max_v = 1e-6f;
#if USE_ARM_NEON
    float32x4_t vmax_vec = vdupq_n_f32(1e-6f);
    int k = 0;
    for (; k + 4 <= K; k += 4) {
        vmax_vec = vmaxq_f32(vmax_vec, vld1q_f32(h + k));
    }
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
            int q = (int)(hp[b] * inv_step + 0.5f);
            if (q > 3) q = 3;
            p1 |= (uint64_t((q >> 1) & 1) << b);
            p0 |= (uint64_t(q & 1) << b);
        }
        A1[w] = p1;
        A0[w] = p0;
        pop1 += __builtin_popcountll(p1);
        pop0 += __builtin_popcountll(p0);
    }
    out_Sq = (pop1 << 1) + pop0;
}

inline void gemv_affine_2bit_scalar_add(
    const uint64_t* __restrict__ W1,
    const uint64_t* __restrict__ W0,
    const float* __restrict__ row_scale,
    const float* __restrict__ b_out,
    const uint64_t* __restrict__ A1,
    const uint64_t* __restrict__ A0,
    float act_scale,
    int32_t Sq,
    int M, int K,
    float* __restrict__ y_accum
) {
    const int W64 = K >> 6;
    const int32_t three_Sq = 3 * Sq;
    for (int r = 0; r < M; ++r) {
        const uint64_t* w1 = W1 + (size_t)r * W64;
        const uint64_t* w0 = W0 + (size_t)r * W64;
        int32_t c11 = 0, cmid = 0, c00 = 0;
        for (int w = 0; w < W64; ++w) {
            const uint64_t p1 = w1[w], p0 = w0[w];
            const uint64_t q1 = A1[w], q0 = A0[w];
            c11  += __builtin_popcountll(p1 & q1);
            cmid += __builtin_popcountll(p1 & q0) + __builtin_popcountll(p0 & q1);
            c00  += __builtin_popcountll(p0 & q0);
        }
        const int32_t dot_u2 = (c11 << 2) + (cmid << 1) + c00;
        const int32_t dot_signed = (dot_u2 << 1) - three_Sq;
        y_accum[r] += b_out[r] + (row_scale[r] * act_scale) * (float)dot_signed;
    }
}

#if USE_ARM_NEON
inline void gemv_affine_2bit_neon_add(
    const uint64_t* __restrict__ W1,
    const uint64_t* __restrict__ W0,
    const float* __restrict__ row_scale,
    const float* __restrict__ b_out,
    const uint64_t* __restrict__ A1,
    const uint64_t* __restrict__ A0,
    float act_scale,
    int32_t Sq,
    int M, int K,
    float* __restrict__ y_accum
) {
    // W64 = K / 64. Para K = 1024 -> W64 = 16 -> 8 vectores de 128 bits (uint64x2_t).
    // DEFERRED EPILOGUE WIDENING:
    //   En bloques de hasta 14 vectores 128-bit (1,792 pesos), la suma acumulada por byte en
    //   acc_mid es a lo sumo 14 * 16 = 224 <= 255 -> CERO overflow en uint8x16_t!
    //   Todo el lazo interno corre con vandq_u64 + vcntq_u8 + vaddq_u8 puro en registros NEON.
    const int W64 = K >> 6;
    const int32_t three_Sq = 3 * Sq;

    for (int r = 0; r < M; ++r) {
        const uint64_t* w1 = W1 + (size_t)r * W64;
        const uint64_t* w0 = W0 + (size_t)r * W64;

        int32_t c11 = 0, cmid = 0, c00 = 0;
        int w = 0;

        while (w + 2 <= W64) {
            int chunk_end = min(W64 & ~1, w + 28); // max 14 pares = 28 uint64 -> max 224/byte
            uint8x16_t a11  = vdupq_n_u8(0);
            uint8x16_t amid = vdupq_n_u8(0);
            uint8x16_t a00  = vdupq_n_u8(0);

            for (; w < chunk_end; w += 2) {
                uint64x2_t p1 = vld1q_u64(w1 + w);
                uint64x2_t p0 = vld1q_u64(w0 + w);
                uint64x2_t q1 = vld1q_u64(A1 + w);
                uint64x2_t q0 = vld1q_u64(A0 + w);

                a11  = vaddq_u8(a11,  vcntq_u8(vreinterpretq_u8_u64(vandq_u64(p1, q1))));
                amid = vaddq_u8(amid, vcntq_u8(vreinterpretq_u8_u64(vandq_u64(p1, q0))));
                amid = vaddq_u8(amid, vcntq_u8(vreinterpretq_u8_u64(vandq_u64(p0, q1))));
                a00  = vaddq_u8(a00,  vcntq_u8(vreinterpretq_u8_u64(vandq_u64(p0, q0))));
            }

            c11  += (int32_t)neon_hsum_u8_16(a11);
            cmid += (int32_t)neon_hsum_u8_16(amid);
            c00  += (int32_t)neon_hsum_u8_16(a00);
        }

        for (; w < W64; ++w) {
            const uint64_t p1 = w1[w], p0 = w0[w];
            const uint64_t q1 = A1[w], q0 = A0[w];
            c11  += __builtin_popcountll(p1 & q1);
            cmid += __builtin_popcountll(p1 & q0) + __builtin_popcountll(p0 & q1);
            c00  += __builtin_popcountll(p0 & q0);
        }

        const int32_t dot_u2 = (c11 << 2) + (cmid << 1) + c00;
        const int32_t dot_signed = (dot_u2 << 1) - three_Sq;
        y_accum[r] += b_out[r] + (row_scale[r] * act_scale) * (float)dot_signed;
    }
}
#endif

inline void gemv_affine_2bit_fast_add(
    const uint64_t* __restrict__ W1, const uint64_t* __restrict__ W0,
    const float* __restrict__ row_scale, const float* __restrict__ b_out,
    const uint64_t* __restrict__ A1, const uint64_t* __restrict__ A0,
    float act_scale, int32_t Sq, int M, int K, float* __restrict__ y_accum
) {
#if USE_ARM_NEON
    gemv_affine_2bit_neon_add(W1, W0, row_scale, b_out, A1, A0, act_scale, Sq, M, K, y_accum);
#else
    gemv_affine_2bit_scalar_add(W1, W0, row_scale, b_out, A1, A0, act_scale, Sq, M, K, y_accum);
#endif
}

// ============================================================================
// 5. EMPAQUETADORES BSH v5.1 Y CODIFICACION SIMPLICIAL
// ============================================================================
inline void pack_bsh126_onehot_4uvec4(const uint64_t z[4], uvec4 out_blk[4]) {
    uint32_t lanes[4][4] = {{0}};
    for (int t = 0; t < 126; ++t) {
        int s = (int)((z[t >> 5] >> ((t & 31) << 1)) & 3ULL);
        int k = (t << 2) + s;
        int b = k / 126;
        int r = k - b * 126;
        lanes[b][r >> 5] |= (1u << (r & 31));
    }
    for (int b = 0; b < 4; ++b) {
        out_blk[b] = {lanes[b][0], lanes[b][1], lanes[b][2], lanes[b][3] & MASK30};
    }
}

inline uvec4 pack_pair_thermometer(float v0, float v1) {
    int k0 = max(0, min(63, (int)lroundf(v0 * 63.0f)));
    int k1 = max(0, min(63, (int)lroundf(v1 * 63.0f)));
    uint32_t lanes[4] = {0, 0, 0, 0};
    for (int i = 0; i < k0; ++i) lanes[i >> 5] |= (1u << (i & 31));
    for (int i = 0; i < k1; ++i) {
        int pos = 63 + i;
        lanes[pos >> 5] |= (1u << (pos & 31));
    }
    return {lanes[0], lanes[1], lanes[2], lanes[3] & MASK30};
}

inline void pack_action_2uvec4(float ax, float ay, uvec4 out_blk[2]) {
    out_blk[0] = pack_pair_thermometer(ax, ay);
    float d0 = 0.5f * (ax + ay);
    float d1 = 0.5f * (ax - ay + 1.0f);
    out_blk[1] = pack_pair_thermometer(d0, d1);
}

inline void encode_from_u_act_to_z252(
    const float* __restrict__ u_act,
    const float* __restrict__ hn_v_act,
    const int* __restrict__ tri_act_idx,
    const float* __restrict__ hn_b,
    int T,
    uint64_t out_z[4]
) {
    out_z[0] = out_z[1] = out_z[2] = out_z[3] = 0ULL;
    constexpr float INV3 = 1.0f / 3.0f;
    for (int t = 0; t < T; ++t) {
        int iu = tri_act_idx[3 * t + 0];
        int iv = tri_act_idx[3 * t + 1];
        int iw = tri_act_idx[3 * t + 2];
        float su = u_act[iu], sv = u_act[iv], sw = u_act[iw];
        float phi_u = hn_v_act[iu] - su;
        float phi_v = hn_v_act[iv] - sv;
        float phi_w = hn_v_act[iw] - sw;
        float phi_b = hn_b[t] - (su + sv + sw) * INV3;

        uint8_t bs = 0;
        float bp = phi_u;
        if (phi_v < bp) { bp = phi_v; bs = 1; }
        if (phi_w < bp) { bp = phi_w; bs = 2; }
        if (phi_b < bp) { bs = 3; }

        out_z[t >> 5] |= (uint64_t(bs) << ((t & 31) << 1));
    }
}

// ============================================================================
// 6. ESTRUCTURA DEL MODELO MOVIL (CARGA EXACTA DE bsh_jepa_v7_mobile.bin)
// ============================================================================
struct MobileJEPA {
    int num_rows = 16;   // F = 1024
    int n_act    = 128;  // M = 128 landmarks
    int T        = 126;  // T = 126 triangulos (32 bytes/estado)
    int n_test   = 0;
    bool loaded_real = false;

    // Pesos Sub-Byte (34.5 KB) + BN + geometria BSH
    vector<uint32_t> W_u32;       // [num_rows * 10 * 4]
    vector<float>    bn_s, bn_b;  // [F]
    vector<uint64_t> W1, W0;      // [n_act * W64]
    vector<float>    rs, bo;      // [n_act]
    vector<float>    hn_v_act;    // [n_act]
    vector<int32_t>  tri_idx;     // [T * 3]
    vector<float>    hn_b;        // [T]

    // Probe lineal 6D [agent_x, agent_y, block_x, block_y, cos, sin]
    vector<float>    probe_coef;  // [6 * (T * 4)]
    vector<float>    probe_bias;  // [6]

    // Episodios reales de test Push-T @ 224x224
    vector<uint64_t> codes_te;    // [n_test * 4]
    vector<float>    u_te;        // [n_test * n_act]
    vector<float>    states_te;   // [n_test * 5]
    vector<float>    act_te;      // [n_test * 2]
    vector<int32_t>  ep_te;       // [n_test]

    template <typename Elem>
    static bool read_vec(ifstream& ifs, vector<Elem>& v, size_t count) {
        v.resize(count);
        return (bool)ifs.read(reinterpret_cast<char*>(v.data()), count * sizeof(Elem));
    }

    bool load_binary(const string& path) {
        ifstream ifs(path, ios::binary);
        if (!ifs) return false;

        int32_t hdr[8] = {0};
        if (!ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return false;
        if (hdr[0] != 0x4A455041) {
            cerr << "[ERROR] Magic invalido en " << path << "\n";
            return false;
        }
        num_rows = hdr[2];
        n_act    = hdr[3];
        T        = hdr[4];
        n_test   = hdr[5];

        const int F = num_rows * 64;
        const int W64 = F >> 6;

        bool ok = true;
        ok &= read_vec(ifs, W_u32,      (size_t)num_rows * 10 * 4);
        ok &= read_vec(ifs, bn_s,       (size_t)F);
        ok &= read_vec(ifs, bn_b,       (size_t)F);
        ok &= read_vec(ifs, W1,         (size_t)n_act * W64);
        ok &= read_vec(ifs, W0,         (size_t)n_act * W64);
        ok &= read_vec(ifs, rs,         (size_t)n_act);
        ok &= read_vec(ifs, bo,         (size_t)n_act);
        ok &= read_vec(ifs, hn_v_act,   (size_t)n_act);
        ok &= read_vec(ifs, tri_idx,    (size_t)T * 3);
        ok &= read_vec(ifs, hn_b,       (size_t)T);
        ok &= read_vec(ifs, probe_coef, (size_t)6 * (T * 4));
        ok &= read_vec(ifs, probe_bias, (size_t)6);
        ok &= read_vec(ifs, codes_te,   (size_t)n_test * 4);
        ok &= read_vec(ifs, u_te,       (size_t)n_test * n_act);
        ok &= read_vec(ifs, states_te,  (size_t)n_test * 5);
        ok &= read_vec(ifs, act_te,     (size_t)n_test * 2);
        ok &= read_vec(ifs, ep_te,      (size_t)n_test);

        loaded_real = ok;
        return ok;
    }

    void init_synthetic() {
        loaded_real = false;
        num_rows = 16; n_act = 128; T = 126; n_test = 64;
        const int F = num_rows * 64;
        const int W64 = F >> 6;
        mt19937_64 rng(42);
        uniform_real_distribution<float> uf(-0.05f, 0.05f);

        W_u32.resize((size_t)num_rows * 10 * 4);
        for (size_t i = 0; i < W_u32.size(); ++i) W_u32[i] = (uint32_t)rng() & ((i % 4 == 3) ? MASK30 : 0xFFFFFFFFu);
        bn_s.assign(F, 0.04f);
        bn_b.assign(F, -10.0f);
        W1.resize((size_t)n_act * W64);
        W0.resize((size_t)n_act * W64);
        for (size_t i = 0; i < W1.size(); ++i) { W1[i] = rng(); W0[i] = rng(); }
        rs.assign(n_act, 0.01f);
        bo.assign(n_act, 0.0f);
        hn_v_act.assign(n_act, 0.5f);
        tri_idx.resize(T * 3);
        for (int t = 0; t < T; ++t) {
            tri_idx[3*t+0] = (t * 3 + 0) % n_act;
            tri_idx[3*t+1] = (t * 3 + 1) % n_act;
            tri_idx[3*t+2] = (t * 3 + 2) % n_act;
        }
        hn_b.assign(T, 0.42f);
        probe_coef.assign((size_t)6 * T * 4, 0.0f);
        probe_bias = {0.5f, 0.5f, 0.5f, 0.5f, 1.0f, 0.0f};

        codes_te.resize((size_t)n_test * 4);
        u_te.resize((size_t)n_test * n_act);
        states_te.resize((size_t)n_test * 5, 256.0f);
        act_te.resize((size_t)n_test * 2, 0.5f);
        ep_te.assign(n_test, 0);
        for (int i = 0; i < n_test; ++i) {
            for (int m = 0; m < n_act; ++m) u_te[(size_t)i * n_act + m] = uf(rng);
            encode_from_u_act_to_z252(&u_te[(size_t)i * n_act], hn_v_act.data(), tri_idx.data(), hn_b.data(), T, &codes_te[(size_t)i * 4]);
        }
    }

    // Decodificar 32 bytes BSH -> estado fisico 6D [ax, ay, bx, by, cos, sin] (en px para x,y)
    array<float, 6> decode_probe_6d(const uint64_t z[4]) const {
        array<float, 6> y = {
            probe_bias[0], probe_bias[1], probe_bias[2],
            probe_bias[3], probe_bias[4], probe_bias[5]
        };
        const int feat_dim = T * 4;
        for (int t = 0; t < T; ++t) {
            int s = (int)((z[t >> 5] >> ((t & 31) << 1)) & 3ULL);
            int col = (t << 2) + s;
            for (int d = 0; d < 6; ++d) {
                y[d] += probe_coef[(size_t)d * feat_dim + col];
            }
        }
        // Convertir posiciones normalizadas a pixeles [0..512]
        for (int d = 0; d < 4; ++d) y[d] *= 512.0f;
        return y;
    }

    // Paso unico del World Model Sub-Byte (NNS 1-bit + BN/ReLU + Exact Affine 2-Bit GEMV + BSH Encode)
    inline void step_world_model(
        const uint64_t zp[4],
        const uint64_t zc[4],
        float ax, float ay,
        float* __restrict__ u_hat,
        uint64_t zn[4],
        float* __restrict__ h_act,
        uint64_t* __restrict__ A1,
        uint64_t* __restrict__ A0
    ) const {
        const int F = num_rows * 64;
        uvec4 Xblk[10];
        pack_bsh126_onehot_4uvec4(zp, &Xblk[0]);
        pack_bsh126_onehot_4uvec4(zc, &Xblk[4]);
        pack_action_2uvec4(ax, ay, &Xblk[8]);

        for (int r = 0; r < num_rows; ++r) {
            int32_t acc[64] = {0};
            const uint32_t* w_row = &W_u32[(size_t)r * 10 * 4];
            for (int b = 0; b < 10; ++b) {
                const uint32_t* wp = w_row + (b << 2);
                uvec4 w = {wp[0], wp[1], wp[2], wp[3] & MASK30};
                eval_block_64_v3_fast(w, Xblk[b], acc);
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
                int f = base + k;
                float v = bn_s[f] * (float)acc[k] + bn_b[f];
                h_act[f] = (v > 0.0f) ? v : 0.0f;
            }
#endif
        }

        float act_scale = 0.0f;
        int32_t Sq = 0;
        quantize_relu_to_u2_planes(h_act, F, A1, A0, act_scale, Sq);
        gemv_affine_2bit_fast_add(
            W1.data(), W0.data(), rs.data(), bo.data(),
            A1, A0, act_scale, Sq, n_act, F, u_hat
        );
        encode_from_u_act_to_z252(u_hat, hn_v_act.data(), tri_idx.data(), hn_b.data(), T, zn);
    }

    // Evaluacion paralela (std::thread, compatible 100% Cxxdroid) de P secuencias de horizonte H
    double rollout_cem_batch(
        const uint64_t z_prev_init[4],
        const uint64_t z_curr_init[4],
        const float* u_curr_init,
        const uint64_t z_goal[4],
        const float* action_seqs, // [P * H * 2]
        int P, int H, int n_threads,
        float* out_costs,
        uint64_t* out_final_codes = nullptr
    ) const {
        const int F = num_rows * 64;
        const int W64 = F >> 6;
        const float inv_2T = 1.0f / (float)(2 * T);

        auto worker = [&](int p_begin, int p_end) {
            vector<float> h_act(F);
            vector<uint64_t> A1(W64), A0(W64);
            vector<float> u_hat(n_act);

            for (int p = p_begin; p < p_end; ++p) {
                uint64_t zp[4], zc[4], zn[4];
                memcpy(zp, z_prev_init, 32);
                memcpy(zc, z_curr_init, 32);
                memcpy(u_hat.data(), u_curr_init, n_act * sizeof(float));

                float total_cost = 0.0f;
                for (int h = 0; h < H; ++h) {
                    const float* ap = &action_seqs[((size_t)p * H + h) * 2];
                    step_world_model(zp, zc, ap[0], ap[1], u_hat.data(), zn, h_act.data(), A1.data(), A0.data());
                    memcpy(zp, zc, 32);
                    memcpy(zc, zn, 32);
                    float step_e = (float)d_topo_fast(zc, z_goal) * inv_2T;
                    total_cost += (h == H - 1) ? (4.0f * step_e) : step_e;
                }
                out_costs[p] = total_cost;
                if (out_final_codes) memcpy(&out_final_codes[(size_t)p * 4], zc, 32);
            }
        };

        auto t0 = chrono::high_resolution_clock::now();
        if (n_threads <= 1 || P < 16) {
            worker(0, P);
        } else {
            int nt = min(n_threads, P);
            vector<thread> pool;
            pool.reserve(nt);
            int chunk = (P + nt - 1) / nt;
            for (int ti = 0; ti < nt; ++ti) {
                int pb = ti * chunk;
                int pe = min(P, pb + chunk);
                if (pb < pe) pool.emplace_back(worker, pb, pe);
            }
            for (auto& th : pool) th.join();
        }
        auto t1 = chrono::high_resolution_clock::now();
        return chrono::duration<double, milli>(t1 - t0).count();
    }
};

// ============================================================================
// 7. VISUALIZACION ASCII EN VIVO EN TERMINAL CXXDROID (ARENA 512x512)
// ============================================================================
void draw_ascii_arena(
    float ax_real, float ay_real, float bx_real, float by_real,
    float ax_pred, float ay_pred, float bx_pred, float by_pred,
    float gx, float gy
) {
    const int W = 44, H = 18;
    vector<string> grid(H, string(W, '.'));
    auto put = [&](float px, float py, char ch) {
        int cx = max(0, min(W - 1, (int)lroundf(px / 512.0f * (W - 1))));
        int cy = max(0, min(H - 1, (int)lroundf(py / 512.0f * (H - 1))));
        grid[cy][cx] = ch;
    };
    put(gx, gy, 'G');
    put(ax_pred, ay_pred, 'a');
    put(bx_pred, by_pred, 't');
    put(ax_real, ay_real, 'A');
    put(bx_real, by_real, 'T');

    cout << "  +" << string(W, '-') << "+\n";
    for (int r = 0; r < H; ++r) cout << "  |" << grid[r] << "|\n";
    cout << "  +" << string(W, '-') << "+\n";
    cout << "  Leyenda: [A]=Agente real  [a]=Agente imaginado  [T]=Pieza T real  [t]=T imaginada  [G]=Meta\n";
}

// ============================================================================
// 8. AUTO-TEST DE PARIDAD BIT-EXACTA (NEON == ESCALAR, 1T == NT)
// ============================================================================
void run_parity_self_test(const MobileJEPA& jm) {
    (void)jm;
    mt19937_64 rng(999);

    // A) SWAR D_topo: LUT vs Escalar vs NEON
    int swar_diffs = 0;
    for (int i = 0; i < 10000; ++i) {
        uint64_t a[4] = {rng(), rng(), rng(), rng()};
        uint64_t b[4] = {rng(), rng(), rng(), rng()};
        int d_lut = 0;
        for (int w = 0; w < 4; ++w)
            for (int bit = 0; bit < 64; bit += 2)
                d_lut += D_TOPO_LUT[(a[w] >> bit) & 3ULL][(b[w] >> bit) & 3ULL];
        int d_fast = d_topo_fast(a, b);
        if (d_lut != d_fast) swar_diffs++;
    }

    // B) NNS v3.0 + 2-Bit GEMV: Escalar vs NEON
    int nns_diffs = 0;
    float gemv_max_diff = 0.0f;
#if USE_ARM_NEON
    {
        uvec4 w = {(uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng() & MASK30};
        uvec4 x = {(uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng(), (uint32_t)rng() & MASK30};
        int32_t acc_s[64] = {0}, acc_n[64] = {0};
        eval_block_64_v3_scalar(w, x, acc_s);
        eval_block_64_v3_neon(w, x, acc_n);
        for (int k = 0; k < 64; ++k) if (acc_s[k] != acc_n[k]) nns_diffs++;

        const int F = jm.num_rows * 64;
        const int W64 = F >> 6;
        vector<float> h(F), ys(jm.n_act, 0.0f), yn(jm.n_act, 0.0f);
        uniform_real_distribution<float> uf(0.0f, 3.0f);
        for (int k = 0; k < F; ++k) h[k] = uf(rng);
        vector<uint64_t> A1(W64), A0(W64);
        float ascale = 0.0f; int32_t Sq = 0;
        quantize_relu_to_u2_planes(h.data(), F, A1.data(), A0.data(), ascale, Sq);
        gemv_affine_2bit_scalar_add(jm.W1.data(), jm.W0.data(), jm.rs.data(), jm.bo.data(), A1.data(), A0.data(), ascale, Sq, jm.n_act, F, ys.data());
        gemv_affine_2bit_neon_add  (jm.W1.data(), jm.W0.data(), jm.rs.data(), jm.bo.data(), A1.data(), A0.data(), ascale, Sq, jm.n_act, F, yn.data());
        for (int m = 0; m < jm.n_act; ++m) gemv_max_diff = max(gemv_max_diff, fabsf(ys[m] - yn[m]));
    }
#endif

    cout << "[PARIDAD] Backend SIMD: " << (USE_ARM_NEON ? "ARM NEON 128-bit (vcntq_u8 + Deferred Epilogue)" : "Scalar/x86 fallback") << "\n";
    cout << "          SWAR D_topo diffs = " << swar_diffs
         << " | NNS v3.0 NEON diffs = " << nns_diffs
         << " | 2-Bit GEMV max_diff = " << scientific << setprecision(2) << gemv_max_diff << fixed << "\n";
}

// ============================================================================
// 9. MAIN: CARGA, ROLLOUT EN VIVO, PLANIFICADOR CEM Y BENCHMARK REAL ARM NEON
// ============================================================================
int main(int argc, char** argv) {
    cout << "========================================================================\n";
    cout << " BSH v5.1 x NNS v3.0 x EXACT 2-BIT GEMV — JEPA WORLD MODEL (34.5 KB)\n";
    cout << " Ejecucion Nativa C++17 + ARM NEON 128-bit (Cxxdroid)\n";
    cout << "========================================================================\n";

    MobileJEPA jm;
    vector<string> search_paths;
    if (argc > 1) search_paths.push_back(argv[1]);
    search_paths.push_back("bsh_jepa_v7_mobile.bin");
    search_paths.push_back("/sdcard/Download/bsh_jepa_v7_mobile.bin");
    search_paths.push_back("/storage/emulated/0/Download/bsh_jepa_v7_mobile.bin");

    string loaded_path;
    for (const auto& p : search_paths) {
        if (jm.load_binary(p)) { loaded_path = p; break; }
    }

    if (jm.loaded_real) {
        cout << "[OK] Cargado binario real: " << loaded_path << "\n";
        cout << "     Arquitectura: R=" << jm.num_rows << " (F=" << jm.num_rows * 64
             << "), Landmarks M=" << jm.n_act << ", Triangulos T=" << jm.T
             << " (32 B/estado) | Frames test=" << jm.n_test << "\n";
    } else {
        cout << "[AVISO] No se encontro 'bsh_jepa_v7_mobile.bin' en ./ ni /sdcard/Download/\n";
        cout << "        Corriendo en modo BENCHMARK SINTETICO (identica arquitectura 34.5 KB).\n";
        jm.init_synthetic();
    }

    double kb_nns = (double)(jm.W_u32.size() * sizeof(uint32_t)) / 1024.0;
    double kb_2b  = (double)((jm.W1.size() + jm.W0.size()) * sizeof(uint64_t)) / 1024.0;
    int hw_threads = max(1, (int)thread::hardware_concurrency());
    cout << "     Huella de pesos: " << fixed << setprecision(2) << (kb_nns + kb_2b)
         << " KB (NNS 1b=" << kb_nns << " KB + 2-Bit GEMV=" << kb_2b << " KB) | CPU threads=" << hw_threads << "\n\n";

    // 1. Paridad bit-exacta
    run_parity_self_test(jm);

    // 2. Benchmark real de CEM (P=256, H=6, 3 iters = 4,608 pasos del World Model por tick!)
    const int P = 256, H = 6, ITERS = 3, ELITE = 32;
    const int idx_prev = (jm.n_test > 10) ? 1 : 0;
    const int idx_curr = (jm.n_test > 10) ? 2 : 0;
    const int idx_goal = (jm.n_test > 10) ? 8 : 0;

    mt19937 rng(42);
    normal_distribution<float> nd(0.0f, 1.0f);
    vector<float> seqs((size_t)P * H * 2);
    for (auto& v : seqs) v = max(0.03f, min(0.97f, 0.5f + 0.16f * nd(rng)));

    vector<float> costs_1t(P), costs_mt(P);

    // Warmup
    jm.rollout_cem_batch(&jm.codes_te[(size_t)idx_prev * 4], &jm.codes_te[(size_t)idx_curr * 4],
                         &jm.u_te[(size_t)idx_curr * jm.n_act], &jm.codes_te[(size_t)idx_goal * 4],
                         seqs.data(), P, H, hw_threads, costs_mt.data());

    const int N_BENCH_TICKS = 5;
    double ms_1t_sum = 0.0, ms_mt_sum = 0.0;
    for (int rep = 0; rep < N_BENCH_TICKS; ++rep) {
        for (int it = 0; it < ITERS; ++it) {
            ms_1t_sum += jm.rollout_cem_batch(
                &jm.codes_te[(size_t)idx_prev * 4], &jm.codes_te[(size_t)idx_curr * 4],
                &jm.u_te[(size_t)idx_curr * jm.n_act], &jm.codes_te[(size_t)idx_goal * 4],
                seqs.data(), P, H, 1, costs_1t.data()
            );
            ms_mt_sum += jm.rollout_cem_batch(
                &jm.codes_te[(size_t)idx_prev * 4], &jm.codes_te[(size_t)idx_curr * 4],
                &jm.u_te[(size_t)idx_curr * jm.n_act], &jm.codes_te[(size_t)idx_goal * 4],
                seqs.data(), P, H, hw_threads, costs_mt.data()
            );
        }
    }
    double ms_1t = ms_1t_sum / N_BENCH_TICKS;
    double ms_mt = ms_mt_sum / N_BENCH_TICKS;
    float mt_diff = 0.0f;
    for (int p = 0; p < P; ++p) mt_diff = max(mt_diff, fabsf(costs_1t[p] - costs_mt[p]));

    cout << "\n========================================================================\n";
    cout << "[BENCHMARK CEM EN SILICIO REAL] P=" << P << ", H=" << H << ", iters=" << ITERS
         << " (" << (P * H * ITERS) << " pasos/tick)\n";
    cout << "========================================================================\n";
    cout << "  • 1 hilo           : " << setprecision(2) << ms_1t << " ms/tick  (" << (1000.0 / max(1e-3, ms_1t)) << " Hz)\n";
    cout << "  • " << hw_threads << " hilos (threads): " << setprecision(2) << ms_mt << " ms/tick  ("
         << (1000.0 / max(1e-3, ms_mt)) << " Hz | Speedup: " << (ms_1t / max(1e-3, ms_mt)) << "x)\n";
    cout << "  • Determinismo 1T == " << hw_threads << "T max_diff: " << setprecision(6) << mt_diff << "\n";
    cout << "  • Costo por paso del World Model (" << hw_threads << "T): "
         << setprecision(2) << (ms_mt * 1000.0 / (P * H * ITERS)) << " us/paso\n";

    // 3. Si tenemos episodios reales, correr imaginacion multi-paso en vivo + planificador CEM completo
    if (jm.loaded_real && jm.n_test > 20) {
        // Buscar un episodio con movimiento real de la pieza T (> 35 px en 6 pasos)
        int start_i = 2;
        for (int i = 2; i + 8 < jm.n_test; ++i) {
            if (jm.ep_te[i - 1] == jm.ep_te[i + 6]) {
                float dx = jm.states_te[(size_t)(i + 6) * 5 + 2] - jm.states_te[(size_t)i * 5 + 2];
                float dy = jm.states_te[(size_t)(i + 6) * 5 + 3] - jm.states_te[(size_t)i * 5 + 3];
                if (sqrtf(dx * dx + dy * dy) > 35.0f) { start_i = i; break; }
            }
        }

        cout << "\n========================================================================\n";
        cout << "[IMAGINACION EN VIVO — ROLLOUT OPEN-LOOP H=1..6 EN EPISODIO TEST #" << jm.ep_te[start_i] << "]\n";
        cout << "========================================================================\n";

        const int F = jm.num_rows * 64;
        vector<float> h_act(F), u_hat(jm.n_act);
        vector<uint64_t> A1(F >> 6), A0(F >> 6);
        uint64_t zp[4], zc[4], zn[4];
        memcpy(zp, &jm.codes_te[(size_t)(start_i - 1) * 4], 32);
        memcpy(zc, &jm.codes_te[(size_t)start_i * 4], 32);
        memcpy(u_hat.data(), &jm.u_te[(size_t)start_i * jm.n_act], jm.n_act * sizeof(float));

        const uint64_t* z_goal = &jm.codes_te[(size_t)(start_i + 6) * 4];
        const float* st_goal   = &jm.states_te[(size_t)(start_i + 6) * 5];

        // Tambien guardamos CSV por si queres graficarlo en Pydroid con matplotlib
        ofstream csv("mobile_rollout_v7.csv");
        csv << "step,ax_real,ay_real,bx_real,by_real,ax_pred,ay_pred,bx_pred,by_pred,d_topo\n";

        cout << "Paso |   Agente Real -> Imaginado (err)  |  Pieza T Real -> Imaginada (err)  | D_topo(real)\n";
        cout << "---------------------------------------------------------------------------------------------\n";
        array<float, 6> last_pred = jm.decode_probe_6d(zc);
        for (int h = 1; h <= 6; ++h) {
            float ax = jm.act_te[(size_t)(start_i + h - 1) * 2 + 0];
            float ay = jm.act_te[(size_t)(start_i + h - 1) * 2 + 1];
            jm.step_world_model(zp, zc, ax, ay, u_hat.data(), zn, h_act.data(), A1.data(), A0.data());
            memcpy(zp, zc, 32);
            memcpy(zc, zn, 32);

            const float* st_gt = &jm.states_te[(size_t)(start_i + h) * 5];
            const uint64_t* z_gt = &jm.codes_te[(size_t)(start_i + h) * 4];
            last_pred = jm.decode_probe_6d(zc);
            int dt = d_topo_fast(zc, z_gt);

            float err_a = hypotf(st_gt[0] - last_pred[0], st_gt[1] - last_pred[1]);
            float err_b = hypotf(st_gt[2] - last_pred[2], st_gt[3] - last_pred[3]);
            cout << " H=" << h << " | (" << setw(3) << (int)st_gt[0] << "," << setw(3) << (int)st_gt[1]
                 << ") -> (" << setw(3) << (int)last_pred[0] << "," << setw(3) << (int)last_pred[1]
                 << ") [" << setw(4) << setprecision(1) << err_a << "px] | ("
                 << setw(3) << (int)st_gt[2] << "," << setw(3) << (int)st_gt[3]
                 << ") -> (" << setw(3) << (int)last_pred[2] << "," << setw(3) << (int)last_pred[3]
                 << ") [" << setw(4) << err_b << "px] | " << setw(3) << dt << "/" << (2 * jm.T) << "\n";

            csv << h << "," << st_gt[0] << "," << st_gt[1] << "," << st_gt[2] << "," << st_gt[3] << ","
                << last_pred[0] << "," << last_pred[1] << "," << last_pred[2] << "," << last_pred[3] << "," << dt << "\n";
        }
        csv.close();

        cout << "\n[MAPA 2D EN H=6 (Real vs Imaginado desde 32 bytes)]\n";
        draw_ascii_arena(st_goal[0], st_goal[1], st_goal[2], st_goal[3],
                         last_pred[0], last_pred[1], last_pred[2], last_pred[3],
                         st_goal[2], st_goal[3]);

        // 4. Planificacion CEM completa en vivo hacia st_goal
        float mu[H][2], sigma[H][2];
        float ag0_x = jm.states_te[(size_t)start_i * 5 + 0] / 512.0f;
        float ag0_y = jm.states_te[(size_t)start_i * 5 + 1] / 512.0f;
        for (int h = 0; h < H; ++h) { mu[h][0] = ag0_x; mu[h][1] = ag0_y; sigma[h][0] = 0.16f; sigma[h][1] = 0.16f; }

        double plan_ms = 0.0;
        vector<int> ord(P);
        iota(ord.begin(), ord.end(), 0);

        for (int it = 0; it < ITERS; ++it) {
            for (int p = 0; p < P; ++p) {
                for (int h = 0; h < H; ++h) {
                    seqs[((size_t)p * H + h) * 2 + 0] = max(0.03f, min(0.97f, mu[h][0] + sigma[h][0] * nd(rng)));
                    seqs[((size_t)p * H + h) * 2 + 1] = max(0.03f, min(0.97f, mu[h][1] + sigma[h][1] * nd(rng)));
                }
            }
            plan_ms += jm.rollout_cem_batch(
                &jm.codes_te[(size_t)(start_i - 1) * 4], &jm.codes_te[(size_t)start_i * 4],
                &jm.u_te[(size_t)start_i * jm.n_act], z_goal,
                seqs.data(), P, H, hw_threads, costs_mt.data()
            );
            nth_element(ord.begin(), ord.begin() + ELITE, ord.end(),
                        [&](int a, int b) { return costs_mt[a] < costs_mt[b]; });
            for (int h = 0; h < H; ++h) {
                float sx = 0, sy = 0;
                for (int e = 0; e < ELITE; ++e) {
                    int idx = ord[e];
                    sx += seqs[((size_t)idx * H + h) * 2 + 0];
                    sy += seqs[((size_t)idx * H + h) * 2 + 1];
                }
                mu[h][0] = sx / ELITE; mu[h][1] = sy / ELITE;
                float vx = 0, vy = 0;
                for (int e = 0; e < ELITE; ++e) {
                    int idx = ord[e];
                    float dx = seqs[((size_t)idx * H + h) * 2 + 0] - mu[h][0];
                    float dy = seqs[((size_t)idx * H + h) * 2 + 1] - mu[h][1];
                    vx += dx * dx; vy += dy * dy;
                }
                sigma[h][0] = max(0.02f, min(0.25f, sqrtf(vx / ELITE)));
                sigma[h][1] = max(0.02f, min(0.25f, sqrtf(vy / ELITE)));
            }
        }

        float cmd_x = mu[0][0] * 512.0f, cmd_y = mu[0][1] * 512.0f;
        float real_x = jm.act_te[(size_t)start_i * 2 + 0] * 512.0f;
        float real_y = jm.act_te[(size_t)start_i * 2 + 1] * 512.0f;
        cout << "\n[CEM PLANNER EN VIVO] Tiempo total (4,608 pasos): " << setprecision(2) << plan_ms << " ms\n";
        cout << "  • Accion planeada por BSH-JEPA : (" << (int)cmd_x << ", " << (int)cmd_y << ") px\n";
        cout << "  • Accion experta del dataset   : (" << (int)real_x << ", " << (int)real_y << ") px\n";
        cout << "  • CSV exportado para Pydroid   : mobile_rollout_v7.csv\n";
    }

    return 0;
}
