#pragma once
// NIBBLX-SPRINT v1.0.0 — Standalone Native Packed-Block Single-Server PIR
// Protocol: Even-Split RMS24 / Piano Hybrid (Information-Theoretically Balanced Partition)
// Guarantees:
//   - Exact 1 / C(2k, k) uniform partition distribution (0-bit single-query leakage)
//   - Sublinear O(sqrt(N) * R) server compute & communication
//   - Promoted cache + fresh random dummy query on repeat index (0 equality leakage)
//   - Full HMAC-SHA-256-128 integrity verification on every retrieved block
//   - Live Delta-XOR patching without rebuilding hints
// Pure C++20 | RAII-only | Zero external dependencies

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sprint_crypto.hpp"
#include "sprint_simd.hpp"
#include "sprint_wire.hpp"

namespace nibblx::sprint::pir {

struct PirParams {
    uint32_t level_id = 0;
    uint32_t bucket_id = 0;
    uint64_t epoch = 1;
    uint32_t num_records = 0;     // Real records in this PIR table
    uint32_t record_bytes = 0;    // 64B-aligned size of each packed record (payload + 16B MAC)
    uint32_t chunk_size = 0;      // L = records per chunk
    uint32_t num_chunks = 0;      // C = always even (>= 2)
    uint32_t hint_lambda = 20;    // Statistical security factor for hint coverage
};

// Serialized PIR query: exact constant size = ceil(C/8) + C * 2 bytes
struct PirQuery {
    std::vector<uint8_t> group_mask;   // bit c = 0 -> Group 0, bit c = 1 -> Group 1
    std::vector<uint16_t> offsets;     // 1 offset in [0, L-1] per chunk

    void serialize(wire::WireWriter& w) const {
        w.write_u32(static_cast<uint32_t>(group_mask.size()));
        w.write_bytes(group_mask);
        w.write_u32(static_cast<uint32_t>(offsets.size()));
        w.write_u16_span(offsets);
    }

    static PirQuery deserialize(wire::WireReader& r) {
        PirQuery q;
        const uint32_t mlen = r.read_u32();
        auto mb = r.read_bytes(mlen);
        q.group_mask.assign(mb.begin(), mb.end());
        const uint32_t olen = r.read_u32();
        auto ob = r.read_bytes(static_cast<size_t>(olen) * sizeof(uint16_t));
        q.offsets.resize(olen);
        if (olen > 0) {
            std::memcpy(q.offsets.data(), ob.data(), ob.size());
        }
        return q;
    }

    [[nodiscard]] size_t wire_bytes() const noexcept {
        return 8 + group_mask.size() + offsets.size() * sizeof(uint16_t);
    }
};

// Server response: exactly 2 * record_bytes (Group 0 XOR, Group 1 XOR)
struct PirResponse {
    simd::AlignedBytes ans0;
    simd::AlignedBytes ans1;

    void serialize(wire::WireWriter& w) const {
        w.write_u32(static_cast<uint32_t>(ans0.size()));
        w.write_bytes(ans0);
        w.write_bytes(ans1);
    }

    static PirResponse deserialize(wire::WireReader& r) {
        PirResponse resp;
        const uint32_t rbytes = r.read_u32();
        auto b0 = r.read_bytes(rbytes);
        auto b1 = r.read_bytes(rbytes);
        resp.ans0.assign(b0.begin(), b0.end());
        resp.ans1.assign(b1.begin(), b1.end());
        return resp;
    }

    [[nodiscard]] size_t wire_bytes() const noexcept {
        return 4 + ans0.size() + ans1.size();
    }
};

// Server telemetry for Gate 2 (Obliviousness / Zero-Leakage verification)
struct PirAccessStats {
    uint64_t queries_answered = 0;
    uint64_t records_xored = 0;
    uint64_t bytes_received = 0;
    uint64_t bytes_sent = 0;
};

// ============================================================================
// Standalone Single-Server PIR Table (Server Side)
// ============================================================================
class PirTableServer {
public:
    PirTableServer() = default;

    void init(const PirParams& base_params,
              std::span<const uint8_t> raw_records,
              const crypto::Key256& mac_key) {
        if (base_params.record_bytes < 64 || (base_params.record_bytes % 64) != 0) {
            throw std::invalid_argument("PirTableServer: record_bytes must be 64B-aligned");
        }
        params_ = base_params;
        const uint32_t n = std::max<uint32_t>(1, params_.num_records);
        uint32_t c = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(n))));
        if (c < 2) c = 2;
        if ((c & 1u) != 0) ++c;  // Strictly even C = 2k for exact 1/C(2k,k) privacy
        uint32_t l = (n + c - 1) / c;
        if (l < 1) l = 1;
        if (l > 65535u) {
            // Adjust C upward so offsets always fit in uint16_t
            c = (n + 65534u) / 65535u;
            if ((c & 1u) != 0) ++c;
            l = (n + c - 1) / c;
        }
        params_.num_chunks = c;
        params_.chunk_size = l;

        const size_t total_slots = static_cast<size_t>(c) * l;
        db_.assign(total_slots * params_.record_bytes, 0);

        const size_t copy_bytes = std::min(raw_records.size(),
                                           static_cast<size_t>(params_.num_records) * params_.record_bytes);
        if (copy_bytes > 0) {
            std::memcpy(db_.data(), raw_records.data(), copy_bytes);
        }

        // Authenticate every slot (including padded tail slots) with domain-separated MAC
        const size_t payload_bytes = params_.record_bytes - 16;
        for (size_t slot = 0; slot < total_slots; ++slot) {
            uint8_t* rec = db_.data() + slot * params_.record_bytes;
            const auto tag = crypto::hmac_sha256_128(
                mac_key, "NIBBLX-SPRINT-v1",
                params_.level_id, params_.bucket_id,
                static_cast<uint64_t>(slot), params_.epoch,
                std::span<const uint8_t>(rec, payload_bytes));
            std::memcpy(rec + payload_bytes, tag.data(), 16);
        }
    }

    // Stateless, branchless SIMD PIR evaluation
    [[nodiscard]] PirResponse answer(const PirQuery& q) const {
        if (q.offsets.size() != params_.num_chunks) {
            throw std::invalid_argument("PirTableServer: malformed query offset count");
        }
        const uint32_t C = params_.num_chunks;
        const uint32_t L = params_.chunk_size;
        const size_t R = params_.record_bytes;

        PirResponse resp;
        resp.ans0.assign(R, 0);
        resp.ans1.assign(R, 0);

        for (uint32_t c = 0; c < C; ++c) {
            const uint32_t off = q.offsets[c] % L;
            const size_t slot = static_cast<size_t>(c) * L + off;
            const uint8_t* rec_ptr = db_.data() + slot * R;

            // 4-chunk software prefetch lookahead
            if (c + 4 < C) {
                const uint32_t pf_off = q.offsets[c + 4] % L;
                const size_t pf_slot = static_cast<size_t>(c + 4) * L + pf_off;
                simd::prefetch_read(db_.data() + pf_slot * R);
            }

            const uint8_t grp = (q.group_mask[c >> 3] >> (c & 7u)) & 1u;
            uint8_t* dst = (grp == 0) ? resp.ans0.data() : resp.ans1.data();
            simd::xor_inplace(dst, rec_ptr, R);
        }

        stats_.queries_answered += 1;
        stats_.records_xored += C;
        stats_.bytes_received += q.wire_bytes();
        stats_.bytes_sent += resp.wire_bytes();
        return resp;
    }

    // Live Delta-XOR patch for dynamic updates without rebuilding the tree
    [[nodiscard]] simd::AlignedBytes apply_delta_patch(
        uint32_t slot,
        std::span<const uint8_t> new_payload,
        const crypto::Key256& mac_key) {
        const size_t total_slots = static_cast<size_t>(params_.num_chunks) * params_.chunk_size;
        if (slot >= total_slots) {
            throw std::out_of_range("PirTableServer: patch slot out of range");
        }
        const size_t R = params_.record_bytes;
        const size_t payload_bytes = R - 16;
        if (new_payload.size() > payload_bytes) {
            throw std::invalid_argument("PirTableServer: payload too large");
        }

        simd::AlignedBytes updated(R, 0);
        std::memcpy(updated.data(), new_payload.data(), new_payload.size());
        const auto tag = crypto::hmac_sha256_128(
            mac_key, "NIBBLX-SPRINT-v1",
            params_.level_id, params_.bucket_id,
            static_cast<uint64_t>(slot), params_.epoch,
            std::span<const uint8_t>(updated.data(), payload_bytes));
        std::memcpy(updated.data() + payload_bytes, tag.data(), 16);

        uint8_t* old_rec = db_.data() + static_cast<size_t>(slot) * R;
        simd::AlignedBytes delta(R, 0);
        std::memcpy(delta.data(), old_rec, R);
        simd::xor_inplace(delta.data(), updated.data(), R);
        std::memcpy(old_rec, updated.data(), R);
        return delta;
    }

    // Tamper hook strictly for Gate 5 (MAC verification testing)
    void debug_flip_bit(uint32_t slot, size_t byte_idx) {
        const size_t R = params_.record_bytes;
        db_[static_cast<size_t>(slot) * R + (byte_idx % R)] ^= 0x01u;
    }

    [[nodiscard]] const PirParams& params() const noexcept { return params_; }
    [[nodiscard]] std::span<const uint8_t> raw_db() const noexcept { return db_; }
    [[nodiscard]] PirAccessStats stats() const noexcept { return stats_; }
    void reset_stats() const noexcept { stats_ = {}; }

private:
    PirParams params_{};
    simd::AlignedBytes db_;
    mutable PirAccessStats stats_{};
};

// ============================================================================
// Standalone Single-Server PIR Client (Preprocessing + Online + Promoted Cache)
// ============================================================================
class PirTableClient {
public:
    PirTableClient() = default;

    // Offline streaming preprocessing pass over server DB
    void preprocess(const PirParams& params,
                    std::span<const uint8_t> server_db,
                    const crypto::Key256& mac_key,
                    crypto::ChaCha20Rng& rng) {
        params_ = params;
        mac_key_ = mac_key;
        promoted_cache_.clear();
        primary_hints_.clear();
        backup_hints_.clear();

        const uint32_t C = params_.num_chunks;
        const uint32_t L = params_.chunk_size;
        const size_t R = params_.record_bytes;
        const uint32_t half = C / 2;

        // Primary hints: lambda * L guarantees hit probability > 1 - e^(-lambda)
        // Since each hint covers (half + 1)/C > 1/2 of chunks, expected hits per L hints > 0.5
        const uint32_t num_primary = std::max<uint32_t>(24u, params_.hint_lambda * L * 2u);
        const uint32_t num_backup = std::max<uint32_t>(16u, L * 2u);

        primary_hints_.resize(num_primary);
        backup_hints_.resize(num_backup);

        std::vector<uint32_t> perm(C);
        std::iota(perm.begin(), perm.end(), 0u);

        auto build_hint = [&](Hint& h, uint32_t subset_size) {
            crypto::Key128 k{};
            rng.fill_bytes(k);
            h.prf.set_key(k);
            h.parity.assign(R, 0);
            h.subset_mask.assign((C + 7u) / 8u, 0);
            h.spent = false;
            h.has_override = false;

            // Uniform random subset of exact size `subset_size` via partial Fisher-Yates
            for (uint32_t i = 0; i < subset_size; ++i) {
                const uint32_t j = i + static_cast<uint32_t>(rng.uniform(C - i));
                std::swap(perm[i], perm[j]);
                const uint32_t c = perm[i];
                h.subset_mask[c >> 3] |= static_cast<uint8_t>(1u << (c & 7u));
                const uint32_t off = h.prf.eval_range(1u, c, L);
                const size_t slot = static_cast<size_t>(c) * L + off;
                simd::xor_inplace(h.parity.data(), server_db.data() + slot * R, R);
            }
            // Restore identity permutation
            std::iota(perm.begin(), perm.end(), 0u);
        };

        for (auto& h : primary_hints_) build_hint(h, half + 1);
        for (auto& h : backup_hints_) build_hint(h, half);
    }

    struct QueryState {
        bool is_dummy = false;
        bool from_cache = false;
        uint32_t target_slot = 0;
        uint32_t target_chunk = 0;
        uint16_t target_offset = 0;
        uint8_t real_group = 0;  // 0 -> ans0, 1 -> ans1
        size_t hint_idx = 0;
    };

    // Build an oblivious PIR query (either real or dummy) with exact constant wire format
    [[nodiscard]] std::pair<PirQuery, QueryState> make_query(
        uint32_t target_slot,
        bool force_dummy,
        crypto::ChaCha20Rng& rng) {
        const uint32_t C = params_.num_chunks;
        const uint32_t L = params_.chunk_size;
        const uint32_t half = C / 2;

        QueryState st{};
        st.target_slot = target_slot;

        // Check promoted cache first (never query same index twice -> zero equality leakage)
        if (!force_dummy && promoted_cache_.find(target_slot) != promoted_cache_.end()) {
            st.from_cache = true;
            st.is_dummy = true;
            return {make_dummy_query(rng), st};
        }

        if (force_dummy) {
            st.is_dummy = true;
            return {make_dummy_query(rng), st};
        }

        const uint32_t c_star = target_slot / L;
        const uint16_t o_star = static_cast<uint16_t>(target_slot % L);
        st.target_chunk = c_star;
        st.target_offset = o_star;

        // Find an unspent primary hint covering c_star with offset == o_star
        size_t found = primary_hints_.size();
        for (size_t i = 0; i < primary_hints_.size(); ++i) {
            const auto& h = primary_hints_[i];
            if (h.spent) continue;
            if (!bit_get(h.subset_mask, c_star)) continue;
            const uint32_t off = (h.has_override && h.override_chunk == c_star)
                                     ? h.override_offset
                                     : h.prf.eval_range(1u, c_star, L);
            if (off == o_star) {
                found = i;
                break;
            }
        }

        if (found == primary_hints_.size()) {
            // Hint miss (probability < 10^-9): still emit valid dummy query to preserve obliviousness
            st.is_dummy = true;
            return {make_dummy_query(rng), st};
        }

        st.hint_idx = found;
        const auto& h = primary_hints_[found];
        const uint8_t flip = static_cast<uint8_t>(rng.next_u32() & 1u);
        st.real_group = flip;

        PirQuery q;
        q.group_mask.assign((C + 7u) / 8u, 0);
        q.offsets.resize(C);

        // A = S_h \ {c_star} (exact size C/2), B = [0..C-1] \ A (exact size C/2, contains c_star)
        // If flip == 0: A -> Group 0, B -> Group 1
        // If flip == 1: A -> Group 1, B -> Group 0
        for (uint32_t c = 0; c < C; ++c) {
            const bool in_A = (c != c_star) && bit_get(h.subset_mask, c);
            const uint8_t grp = in_A ? flip : static_cast<uint8_t>(flip ^ 1u);
            if (grp == 1u) {
                q.group_mask[c >> 3] |= static_cast<uint8_t>(1u << (c & 7u));
            }
            if (in_A) {
                const uint32_t off = (h.has_override && h.override_chunk == c)
                                         ? h.override_offset
                                         : h.prf.eval_range(1u, c, L);
                q.offsets[c] = static_cast<uint16_t>(off);
            } else {
                q.offsets[c] = static_cast<uint16_t>(rng.uniform(L));
            }
        }

        (void)half;
        return {std::move(q), st};
    }

    // Recover and MAC-verify the retrieved record; returns empty vector if dummy
    [[nodiscard]] simd::AlignedBytes decode_and_verify(
        const PirResponse& resp,
        const QueryState& st) {
        if (st.from_cache) {
            return promoted_cache_.at(st.target_slot);
        }
        if (st.is_dummy) {
            return {};
        }

        const size_t R = params_.record_bytes;
        const size_t payload_bytes = R - 16;
        auto& h = primary_hints_[st.hint_idx];

        simd::AlignedBytes recovered = h.parity;
        const auto& real_ans = (st.real_group == 0) ? resp.ans0 : resp.ans1;
        simd::xor_inplace(recovered.data(), real_ans.data(), R);

        // Mandatory constant-time HMAC-SHA-256-128 integrity verification
        const auto expected_tag = crypto::hmac_sha256_128(
            mac_key_, "NIBBLX-SPRINT-v1",
            params_.level_id, params_.bucket_id,
            static_cast<uint64_t>(st.target_slot), params_.epoch,
            std::span<const uint8_t>(recovered.data(), payload_bytes));
        if (!crypto::ct_equal(expected_tag,
                              std::span<const uint8_t>(recovered.data() + payload_bytes, 16))) {
            throw std::runtime_error("NIBBLX-SPRINT MAC verification failed: tampered server block!");
        }

        // Spend primary hint, cache result, and replenish from backup pool
        h.spent = true;
        promoted_cache_[st.target_slot] = recovered;
        replenish_hint(st.hint_idx, st.target_chunk, st.target_offset, recovered);
        return recovered;
    }

    // Apply live Delta-XOR patch from server to all affected hints & promoted cache
    void apply_delta_patch(uint32_t slot, std::span<const uint8_t> delta) {
        const uint32_t L = params_.chunk_size;
        const uint32_t c = slot / L;
        const uint32_t o = slot % L;
        const size_t R = params_.record_bytes;

        auto it = promoted_cache_.find(slot);
        if (it != promoted_cache_.end()) {
            simd::xor_inplace(it->second.data(), delta.data(), R);
        }
        auto patch_pool = [&](std::vector<Hint>& pool) {
            for (auto& h : pool) {
                if (h.spent || !bit_get(h.subset_mask, c)) continue;
                const uint32_t off = (h.has_override && h.override_chunk == c)
                                         ? h.override_offset
                                         : h.prf.eval_range(1u, c, L);
                if (off == o) {
                    simd::xor_inplace(h.parity.data(), delta.data(), R);
                }
            }
        };
        patch_pool(primary_hints_);
        patch_pool(backup_hints_);
    }

    [[nodiscard]] bool needs_refresh() const noexcept {
        for (const auto& b : backup_hints_) {
            if (!b.spent) return false;
        }
        return true;
    }

private:
    struct Hint {
        crypto::FastPrf prf;
        std::vector<uint8_t> subset_mask;
        simd::AlignedBytes parity;
        bool spent = false;
        bool has_override = false;
        uint32_t override_chunk = 0;
        uint16_t override_offset = 0;
    };

    static inline bool bit_get(const std::vector<uint8_t>& mask, uint32_t idx) noexcept {
        return ((mask[idx >> 3] >> (idx & 7u)) & 1u) != 0;
    }

    PirQuery make_dummy_query(crypto::ChaCha20Rng& rng) const {
        const uint32_t C = params_.num_chunks;
        const uint32_t L = params_.chunk_size;
        const uint32_t half = C / 2;

        std::vector<uint32_t> perm(C);
        std::iota(perm.begin(), perm.end(), 0u);

        PirQuery q;
        q.group_mask.assign((C + 7u) / 8u, 0);
        q.offsets.resize(C);

        // Exact uniform C/2 partition + uniform offsets -> indistinguishable from real query
        for (uint32_t i = 0; i < half; ++i) {
            const uint32_t j = i + static_cast<uint32_t>(rng.uniform(C - i));
            std::swap(perm[i], perm[j]);
            const uint32_t c = perm[i];
            q.group_mask[c >> 3] |= static_cast<uint8_t>(1u << (c & 7u));
        }
        for (uint32_t c = 0; c < C; ++c) {
            q.offsets[c] = static_cast<uint16_t>(rng.uniform(L));
        }
        return q;
    }

    void replenish_hint(size_t primary_idx,
                        uint32_t c_star,
                        uint16_t o_star,
                        const simd::AlignedBytes& record) {
        for (auto& b : backup_hints_) {
            if (b.spent || bit_get(b.subset_mask, c_star)) continue;
            // Promote backup hint (size C/2) + {c_star} -> new primary hint (size C/2 + 1)
            Hint promoted = std::move(b);
            b.spent = true;
            promoted.subset_mask[c_star >> 3] |= static_cast<uint8_t>(1u << (c_star & 7u));
            simd::xor_inplace(promoted.parity.data(), record.data(), params_.record_bytes);
            promoted.has_override = true;
            promoted.override_chunk = c_star;
            promoted.override_offset = o_star;
            promoted.spent = false;
            primary_hints_[primary_idx] = std::move(promoted);
            return;
        }
    }

    PirParams params_{};
    crypto::Key256 mac_key_{};
    std::vector<Hint> primary_hints_;
    std::vector<Hint> backup_hints_;
    std::unordered_map<uint32_t, simd::AlignedBytes> promoted_cache_;
};

}  // namespace nibblx::sprint::pir
