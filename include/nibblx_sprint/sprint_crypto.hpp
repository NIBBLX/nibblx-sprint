#pragma once
// NIBBLX-SPRINT v1.0.0 — Standalone Cryptographic Primitives
// Zero-dependency Pure C++20 | RAII-only | Constant-time MAC & Batched PRF
// Brand: NIBBLX · 4 BITS (0xNB) — "Own Every Bit."

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string_view>

#if defined(__AES__) && defined(__x86_64__)
#include <wmmintrin.h>
#define NIBBLX_SPRINT_HAS_AESNI 1
#else
#define NIBBLX_SPRINT_HAS_AESNI 0
#endif

#if defined(_WIN32)
#include <windows.h>
#include <bcrypt.h>
#endif

namespace nibblx::sprint::crypto {

using Key128 = std::array<uint8_t, 16>;
using Key256 = std::array<uint8_t, 32>;
using Tag128 = std::array<uint8_t, 16>;
using Hash256 = std::array<uint8_t, 32>;

// Constant-time byte array comparison (zero timing leakage)
inline bool ct_equal(std::span<const uint8_t> a, std::span<const uint8_t> b) noexcept {
    if (a.size() != b.size()) return false;
    uint8_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0;
}

// Fill buffer with OS cryptographic entropy
inline void fill_os_random(std::span<uint8_t> out) {
    if (out.empty()) return;
#if defined(_WIN32)
    NTSTATUS status = BCryptGenRandom(
        nullptr, out.data(), static_cast<ULONG>(out.size()),
        BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (status != 0) {
        throw std::runtime_error("OS CSPRNG (BCryptGenRandom) failed");
    }
#else
    std::ifstream urandom("/dev/urandom", std::ios::binary);
    if (!urandom.is_open()) {
        throw std::runtime_error("OS CSPRNG (/dev/urandom) unavailable");
    }
    urandom.read(reinterpret_cast<char*>(out.data()),
                 static_cast<std::streamsize>(out.size()));
    if (!urandom) {
        throw std::runtime_error("OS CSPRNG short read");
    }
#endif
}

// ============================================================================
// Standalone SHA-256 (FIPS 180-4) + HMAC-SHA-256-128 (RFC 2104)
// ============================================================================
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(std::span<const uint8_t> data) noexcept {
        size_t offset = 0;
        while (offset < data.size()) {
            const size_t take = std::min(64 - buf_len_, data.size() - offset);
            std::memcpy(buf_.data() + buf_len_, data.data() + offset, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
    }

    void update_u64_le(uint64_t v) noexcept {
        std::array<uint8_t, 8> b{};
        for (size_t i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
        update(b);
    }

    void update_u32_le(uint32_t v) noexcept {
        std::array<uint8_t, 4> b{};
        for (size_t i = 0; i < 4; ++i) b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
        update(b);
    }

    void update_str(std::string_view s) noexcept {
        update(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(s.data()), s.size()));
    }

    Hash256 finalize() noexcept {
        const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_.data() + buf_len_, 0, 64 - buf_len_);
            compress(buf_.data());
            buf_len_ = 0;
        }
        std::memset(buf_.data() + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        }
        compress(buf_.data());

        Hash256 out{};
        for (size_t i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return out;
    }

    static Hash256 hash(std::span<const uint8_t> data) noexcept {
        Sha256 ctx;
        ctx.update(data);
        return ctx.finalize();
    }

private:
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    void compress(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   (static_cast<uint32_t>(block[4 * i + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t bit_len_ = 0;
    size_t buf_len_ = 0;
};

inline Tag128 hmac_sha256_128(
    const Key256& key,
    std::string_view domain_sep,
    uint32_t level_id,
    uint32_t bucket_id,
    uint64_t slot_idx,
    uint64_t epoch,
    std::span<const uint8_t> payload) noexcept {
    std::array<uint8_t, 64> k_ipad{};
    std::array<uint8_t, 64> k_opad{};
    for (size_t i = 0; i < 32; ++i) {
        k_ipad[i] = static_cast<uint8_t>(key[i] ^ 0x36u);
        k_opad[i] = static_cast<uint8_t>(key[i] ^ 0x5cu);
    }
    for (size_t i = 32; i < 64; ++i) {
        k_ipad[i] = 0x36u;
        k_opad[i] = 0x5cu;
    }

    Sha256 inner;
    inner.update(k_ipad);
    inner.update_str(domain_sep);
    inner.update_u32_le(level_id);
    inner.update_u32_le(bucket_id);
    inner.update_u64_le(slot_idx);
    inner.update_u64_le(epoch);
    inner.update(payload);
    const Hash256 inner_hash = inner.finalize();

    Sha256 outer;
    outer.update(k_opad);
    outer.update(inner_hash);
    const Hash256 full = outer.finalize();

    Tag128 tag{};
    std::memcpy(tag.data(), full.data(), 16);
    return tag;
}

// ============================================================================
// Standalone ChaCha20 CSPRNG (RFC 8439)
// ============================================================================
class ChaCha20Rng {
public:
    ChaCha20Rng() {
        Key256 seed{};
        fill_os_random(seed);
        init(seed, 0);
    }

    explicit ChaCha20Rng(const Key256& seed, uint64_t stream_id = 0) noexcept {
        init(seed, stream_id);
    }

    uint64_t next_u64() noexcept {
        if (pos_ + 8 > 64) refill();
        uint64_t v = 0;
        std::memcpy(&v, buf_.data() + pos_, 8);
        pos_ += 8;
        return v;
    }

    uint32_t next_u32() noexcept {
        if (pos_ + 4 > 64) refill();
        uint32_t v = 0;
        std::memcpy(&v, buf_.data() + pos_, 4);
        pos_ += 4;
        return v;
    }

    // Unbiased uniform integer in [0, bound) via Lemire's method
    uint64_t uniform(uint64_t bound) noexcept {
        if (bound <= 1) return 0;
        const uint64_t threshold = (0ULL - bound) % bound;
        while (true) {
            const uint64_t r = next_u64();
            if (r >= threshold) return r % bound;
        }
    }

    void fill_bytes(std::span<uint8_t> out) noexcept {
        size_t offset = 0;
        while (offset < out.size()) {
            if (pos_ >= 64) refill();
            const size_t take = std::min(64 - pos_, out.size() - offset);
            std::memcpy(out.data() + offset, buf_.data() + pos_, take);
            pos_ += take;
            offset += take;
        }
    }

private:
    static inline void qround(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) noexcept {
        a += b; d = std::rotl(d ^ a, 16);
        c += d; b = std::rotl(b ^ c, 12);
        a += b; d = std::rotl(d ^ a, 8);
        c += d; b = std::rotl(b ^ c, 7);
    }

    void init(const Key256& seed, uint64_t stream_id) noexcept {
        state_[0] = 0x61707865u;
        state_[1] = 0x3320646eu;
        state_[2] = 0x79622d32u;
        state_[3] = 0x6b206574u;
        for (int i = 0; i < 8; ++i) {
            std::memcpy(&state_[4 + i], seed.data() + 4 * i, 4);
        }
        state_[12] = 0;
        state_[13] = 0;
        state_[14] = static_cast<uint32_t>(stream_id & 0xFFFFFFFFu);
        state_[15] = static_cast<uint32_t>(stream_id >> 32);
        pos_ = 64;
    }

    void refill() noexcept {
        std::array<uint32_t, 16> x = state_;
        for (int i = 0; i < 10; ++i) {
            qround(x[0], x[4], x[8], x[12]);
            qround(x[1], x[5], x[9], x[13]);
            qround(x[2], x[6], x[10], x[14]);
            qround(x[3], x[7], x[11], x[15]);
            qround(x[0], x[5], x[10], x[15]);
            qround(x[1], x[6], x[11], x[12]);
            qround(x[2], x[7], x[8], x[13]);
            qround(x[3], x[4], x[9], x[14]);
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t v = x[i] + state_[i];
            std::memcpy(buf_.data() + 4 * i, &v, 4);
        }
        if (++state_[12] == 0) ++state_[13];
        pos_ = 0;
    }

    std::array<uint32_t, 16> state_{};
    std::array<uint8_t, 64> buf_{};
    size_t pos_ = 64;
};

// ============================================================================
// Hardware-Accelerated PRF for Piano/RMS24 Hint Generation
// Uses AES-NI when available; constant-time SplitMix/SipHash-style ChaCha fallback
// ============================================================================
class FastPrf {
public:
    FastPrf() noexcept = default;
    explicit FastPrf(const Key128& key) noexcept { set_key(key); }

    void set_key(const Key128& key) noexcept {
        key_ = key;
#if NIBBLX_SPRINT_HAS_AESNI
        __m128i k = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key.data()));
        rk_[0] = k;
        rk_[1] = expand_step(rk_[0], _mm_aeskeygenassist_si128(rk_[0], 0x01));
        rk_[2] = expand_step(rk_[1], _mm_aeskeygenassist_si128(rk_[1], 0x02));
        rk_[3] = expand_step(rk_[2], _mm_aeskeygenassist_si128(rk_[2], 0x04));
        rk_[4] = expand_step(rk_[3], _mm_aeskeygenassist_si128(rk_[3], 0x08));
        rk_[5] = expand_step(rk_[4], _mm_aeskeygenassist_si128(rk_[4], 0x10));
        rk_[6] = expand_step(rk_[5], _mm_aeskeygenassist_si128(rk_[5], 0x20));
        rk_[7] = expand_step(rk_[6], _mm_aeskeygenassist_si128(rk_[6], 0x40));
        rk_[8] = expand_step(rk_[7], _mm_aeskeygenassist_si128(rk_[7], 0x80));
        rk_[9] = expand_step(rk_[8], _mm_aeskeygenassist_si128(rk_[8], 0x1b));
        rk_[10] = expand_step(rk_[9], _mm_aeskeygenassist_si128(rk_[9], 0x36));
#endif
    }

    inline uint64_t eval_u64(uint64_t domain, uint64_t index) const noexcept {
#if NIBBLX_SPRINT_HAS_AESNI
        __m128i m = _mm_set_epi64x(static_cast<long long>(domain),
                                   static_cast<long long>(index));
        m = _mm_xor_si128(m, rk_[0]);
        for (int r = 1; r < 10; ++r) m = _mm_aesenc_si128(m, rk_[r]);
        m = _mm_aesenclast_si128(m, rk_[10]);
        return static_cast<uint64_t>(_mm_cvtsi128_si64(m));
#else
        // SipHash-2-4 inspired ARX PRF fallback
        uint64_t k0 = 0, k1 = 0;
        std::memcpy(&k0, key_.data(), 8);
        std::memcpy(&k1, key_.data() + 8, 8);
        uint64_t v0 = k0 ^ 0x736f6d6570736575ULL;
        uint64_t v1 = k1 ^ 0x646f72616e646f6dULL;
        uint64_t v2 = k0 ^ 0x6c7967656e657261ULL;
        uint64_t v3 = k1 ^ 0x7465646279746573ULL;
        auto sipround = [&]() noexcept {
            v0 += v1; v1 = std::rotl(v1, 13); v1 ^= v0; v0 = std::rotl(v0, 32);
            v2 += v3; v3 = std::rotl(v3, 16); v3 ^= v2;
            v0 += v3; v3 = std::rotl(v3, 21); v3 ^= v0;
            v2 += v1; v1 = std::rotl(v1, 17); v1 ^= v2; v2 = std::rotl(v2, 32);
        };
        v3 ^= domain; sipround(); sipround(); v0 ^= domain;
        v3 ^= index;  sipround(); sipround(); v0 ^= index;
        v2 ^= 0xffULL;
        sipround(); sipround(); sipround(); sipround();
        return v0 ^ v1 ^ v2 ^ v3;
#endif
    }

    inline uint32_t eval_range(uint64_t domain, uint64_t index, uint32_t bound) const noexcept {
        if (bound <= 1) return 0;
        // Fast unbiased multiply-shift (fastrange) over 64-bit PRF output
        const uint64_t h = eval_u64(domain, index);
        return static_cast<uint32_t>((static_cast<__uint128_t>(h) * bound) >> 64);
    }

    const Key128& key() const noexcept { return key_; }

private:
#if NIBBLX_SPRINT_HAS_AESNI
    static inline __m128i expand_step(__m128i key, __m128i keygen) noexcept {
        keygen = _mm_shuffle_epi32(keygen, _MM_SHUFFLE(3, 3, 3, 3));
        key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
        key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
        key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
        return _mm_xor_si128(key, keygen);
    }
    alignas(16) __m128i rk_[11]{};
#endif
    Key128 key_{};
};

}  // namespace nibblx::sprint::crypto
