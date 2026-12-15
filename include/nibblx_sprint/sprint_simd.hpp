#pragma once
// NIBBLX-SPRINT v1.0.0 — Standalone SIMD Kernels & Aligned Memory
// AVX-512F / AVX2+FMA / ARM NEON / Portable C++20 Fallback
// RAII-only | Zero raw new/delete/malloc/free

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#define NIBBLX_SPRINT_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define NIBBLX_SPRINT_AVX2 1
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define NIBBLX_SPRINT_NEON 1
#endif

namespace nibblx::sprint::simd {

inline constexpr size_t kCacheLine = 64;

inline constexpr size_t align_up(size_t value, size_t alignment = kCacheLine) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

// 64-byte aligned RAII allocator for std::vector (C++20 std::align_val_t via std::allocator_traits)
template <typename T, size_t Alignment = kCacheLine>
struct AlignedAllocator {
    using value_type = T;

    AlignedAllocator() noexcept = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n == 0) return nullptr;
        const size_t bytes = align_up(n * sizeof(T), Alignment);
        return static_cast<T*>(::operator new(bytes, std::align_val_t{Alignment}));
    }

    void deallocate(T* p, size_t) noexcept {
        if (p != nullptr) {
            ::operator delete(p, std::align_val_t{Alignment});
        }
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    template <typename U>
    bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept { return false; }
};

using AlignedBytes = std::vector<uint8_t, AlignedAllocator<uint8_t, kCacheLine>>;

// Software prefetch hint
inline void prefetch_read(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#else
    (void)ptr;
#endif
}

// ============================================================================
// High-Throughput Branchless Dual-Accumulator SIMD XOR (dst ^= src)
// ============================================================================
inline void xor_inplace(uint8_t* __restrict dst,
                        const uint8_t* __restrict src,
                        size_t nbytes) noexcept {
    size_t i = 0;
#if defined(NIBBLX_SPRINT_AVX512)
    for (; i + 128 <= nbytes; i += 128) {
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + i));
        __m512i d1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + i + 64));
        __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
        __m512i s1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i + 64));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_xor_si512(d0, s0));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i + 64), _mm512_xor_si512(d1, s1));
    }
    for (; i + 64 <= nbytes; i += 64) {
        __m512i d0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + i));
        __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_xor_si512(d0, s0));
    }
#elif defined(NIBBLX_SPRINT_AVX2)
    for (; i + 64 <= nbytes; i += 64) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d0, s0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_xor_si256(d1, s1));
    }
    for (; i + 32 <= nbytes; i += 32) {
        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d0, s0));
    }
#elif defined(NIBBLX_SPRINT_NEON)
    for (; i + 32 <= nbytes; i += 32) {
        uint8x16_t d0 = vld1q_u8(dst + i);
        uint8x16_t d1 = vld1q_u8(dst + i + 16);
        uint8x16_t s0 = vld1q_u8(src + i);
        uint8x16_t s1 = vld1q_u8(src + i + 16);
        vst1q_u8(dst + i, veorq_u8(d0, s0));
        vst1q_u8(dst + i + 16, veorq_u8(d1, s1));
    }
#endif
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t dv = 0, sv = 0;
        std::memcpy(&dv, dst + i, 8);
        std::memcpy(&sv, src + i, 8);
        dv ^= sv;
        std::memcpy(dst + i, &dv, 8);
    }
    for (; i < nbytes; ++i) {
        dst[i] ^= src[i];
    }
}

// ============================================================================
// SIMD FP32 Inner Product
// ============================================================================
inline float dot_fp32(const float* __restrict a,
                      const float* __restrict b,
                      size_t dim) noexcept {
    size_t i = 0;
    float sum = 0.0f;
#if defined(NIBBLX_SPRINT_AVX512)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32 <= dim; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= dim; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, _mm512_add_ps(acc0, acc1));
    for (int k = 0; k < 16; ++k) sum += lanes[k];
#elif defined(NIBBLX_SPRINT_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= dim; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m256 total = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(total, 1);
    __m128 lo = _mm256_castps256_ps128(total);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    sum = _mm_cvtss_f32(s);
#elif defined(NIBBLX_SPRINT_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= dim; i += 4) {
        acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum = vaddvq_f32(acc);
#endif
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// ============================================================================
// SIMD SQ8 (Per-Vector Affine int8) Dot Product against FP32 Query
// Stored vector: v_j ≈ scale * q_j + offset, where q_j in [-127, 127]
// <v, query> = scale * sum_j(q_j * query_j) + offset * sum_j(query_j)
// ============================================================================
inline float dot_sq8_fp32(const int8_t* __restrict qvec,
                          float scale,
                          float offset,
                          const float* __restrict query,
                          float query_sum,
                          size_t dim) noexcept {
    size_t i = 0;
    float acc = 0.0f;
#if defined(NIBBLX_SPRINT_AVX512)
    __m512 vsum = _mm512_setzero_ps();
    for (; i + 16 <= dim; i += 16) {
        __m128i qi8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qvec + i));
        __m512i qi32 = _mm512_maskz_cvtepi8_epi32(0xFFFFu, qi8);
        __m512 qf = _mm512_maskz_cvtepi32_ps(0xFFFFu, qi32);
        __m512 qy = _mm512_loadu_ps(query + i);
        vsum = _mm512_fmadd_ps(qf, qy, vsum);
    }
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, vsum);
    for (int k = 0; k < 16; ++k) acc += lanes[k];
#elif defined(NIBBLX_SPRINT_AVX2)
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m128i qi8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qvec + i));
        __m256i qi32 = _mm256_cvtepi8_epi32(qi8);
        __m256 qf = _mm256_cvtepi32_ps(qi32);
        __m256 qy = _mm256_loadu_ps(query + i);
        vsum = _mm256_fmadd_ps(qf, qy, vsum);
    }
    __m128 hi = _mm256_extractf128_ps(vsum, 1);
    __m128 lo = _mm256_castps256_ps128(vsum);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    acc = _mm_cvtss_f32(s);
#endif
    for (; i < dim; ++i) {
        acc += static_cast<float>(qvec[i]) * query[i];
    }
    return scale * acc + offset * query_sum;
}

inline float l2_norm_sq(const float* a, size_t dim) noexcept {
    return dot_fp32(a, a, dim);
}

inline float vec_sum(const float* a, size_t dim) noexcept {
    float s = 0.0f;
    for (size_t i = 0; i < dim; ++i) s += a[i];
    return s;
}

inline const char* active_simd_isa() noexcept {
#if defined(NIBBLX_SPRINT_AVX512)
    return "AVX-512F";
#elif defined(NIBBLX_SPRINT_AVX2)
    return "AVX2+FMA";
#elif defined(NIBBLX_SPRINT_NEON)
    return "ARM-NEON";
#else
    return "Portable-Scalar";
#endif
}

}  // namespace nibblx::sprint::simd
