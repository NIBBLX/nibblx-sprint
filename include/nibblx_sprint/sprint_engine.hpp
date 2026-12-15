#pragma once
// NIBBLX-SPRINT v1.0.0 — Complete Standalone Private Vector Search Engine
// Implements SPRINT Algorithm 1 (Single Query) & Algorithm 4 (Norm-Normalized Batch Queries)
// Pure C++20 | RAII-only | Zero external dependencies | Zero-copy wire path

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sprint_crypto.hpp"
#include "sprint_index.hpp"
#include "sprint_pbc.hpp"
#include "sprint_simd.hpp"

namespace nibblx::sprint {

struct SearchResult {
    uint64_t global_id = 0;
    float score = 0.0f;
};

struct SearchTimings {
    double server_ms = 0.0;
    double client_ms = 0.0;
    double serdes_ms = 0.0;
    size_t upload_bytes = 0;
    size_t download_bytes = 0;
    uint32_t rounds = 0;
};

// ============================================================================
// SprintServer: Hosts Level-Partitioned PBC-PIR Tables
// ============================================================================
class SprintServer {
public:
    void init(const index::SprintTreeIndex& tree,
              uint32_t beam_width,
              const crypto::Key256& mac_key,
              uint64_t epoch = 1) {
        if (beam_width == 0) {
            throw std::invalid_argument("SprintServer: beam_width must be >= 1");
        }
        config_ = tree.config;
        layout_ = tree.layout;
        l2_alpha_ = tree.l2_alpha;
        beam_width_ = beam_width;
        epoch_ = epoch;
        mac_key_ = mac_key;

        level0_count_ = tree.level0_count;
        level0_entries_ = tree.level0_entries;

        level_branching_.clear();
        level_servers_.clear();
        level_servers_.resize(tree.pir_levels.size());
        level_branching_.reserve(tree.pir_levels.size());

        for (size_t i = 0; i < tree.pir_levels.size(); ++i) {
            const auto& lv = tree.pir_levels[i];
            level_branching_.push_back(lv.branching_factor);
            level_servers_[i].init(
                lv.level_id,
                lv.num_blocks,
                lv.record_bytes,
                beam_width_,
                epoch_,
                lv.packed_data,
                mac_key_);
        }
    }

    // Answer a single PIR level over wire bytes (zero-copy POD framing)
    [[nodiscard]] std::vector<uint8_t> answer_level_wire(
        size_t level_idx,
        std::span<const uint8_t> query_bytes,
        double* out_server_ms = nullptr,
        double* out_serdes_ms = nullptr) const {
        if (level_idx >= level_servers_.size()) {
            throw std::out_of_range("SprintServer: level_idx out of range");
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto q = pbc::PbcBatchQuery::from_bytes(query_bytes);
        const auto t1 = std::chrono::steady_clock::now();
        const auto resp = level_servers_[level_idx].answer_batch(q);
        const auto t2 = std::chrono::steady_clock::now();
        auto resp_bytes = resp.to_bytes();
        const auto t3 = std::chrono::steady_clock::now();

        if (out_server_ms) {
            *out_server_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        }
        if (out_serdes_ms) {
            *out_serdes_ms += std::chrono::duration<double, std::milli>(t1 - t0).count() +
                              std::chrono::duration<double, std::milli>(t3 - t2).count();
        }
        return resp_bytes;
    }

    // Live Delta-XOR patch on a specific level & packed block
    [[nodiscard]] pbc::PbcLevelServer::PatchDeltas apply_delta_patch(
        size_t level_idx,
        uint32_t block_idx,
        std::span<const uint8_t> new_payload) {
        return level_servers_.at(level_idx).apply_delta_patch(block_idx, new_payload, mac_key_);
    }

    // Tamper hook strictly for Gate 5 verification
    void debug_flip_bit(size_t level_idx, uint32_t block_idx, size_t byte_idx) {
        level_servers_.at(level_idx).debug_flip_bit_in_block(block_idx, byte_idx);
    }

    [[nodiscard]] const index::IndexConfig& config() const noexcept { return config_; }
    [[nodiscard]] const index::VectorLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] float l2_alpha() const noexcept { return l2_alpha_; }
    [[nodiscard]] uint32_t beam_width() const noexcept { return beam_width_; }
    [[nodiscard]] uint32_t level0_count() const noexcept { return level0_count_; }
    [[nodiscard]] std::span<const uint8_t> level0_entries() const noexcept { return level0_entries_; }
    [[nodiscard]] size_t num_pir_levels() const noexcept { return level_servers_.size(); }
    [[nodiscard]] uint32_t level_branching(size_t idx) const { return level_branching_.at(idx); }
    [[nodiscard]] const pbc::PbcLevelServer& level_server(size_t idx) const { return level_servers_.at(idx); }

    [[nodiscard]] pir::PirAccessStats total_stats() const noexcept {
        pir::PirAccessStats s{};
        for (const auto& lv : level_servers_) {
            const auto ls = lv.total_stats();
            s.queries_answered += ls.queries_answered;
            s.records_xored += ls.records_xored;
            s.bytes_received += ls.bytes_received;
            s.bytes_sent += ls.bytes_sent;
        }
        return s;
    }

    void reset_stats() const noexcept {
        for (const auto& lv : level_servers_) lv.reset_stats();
    }

private:
    index::IndexConfig config_{};
    index::VectorLayout layout_{};
    float l2_alpha_ = 0.0f;
    uint32_t beam_width_ = 4;
    uint64_t epoch_ = 1;
    crypto::Key256 mac_key_{};

    uint32_t level0_count_ = 0;
    simd::AlignedBytes level0_entries_;
    std::vector<uint32_t> level_branching_;
    std::vector<pbc::PbcLevelServer> level_servers_;
};

// ============================================================================
// SprintClient: L0 Cache, Norm-Safe Beam Search (Alg 1 & 4), Dedup & MAC Check
// ============================================================================
class SprintClient {
public:
    void preprocess(const SprintServer& server,
                    const crypto::Key256& mac_key,
                    uint64_t rng_seed = 0) {
        config_ = server.config();
        layout_ = server.layout();
        l2_alpha_ = server.l2_alpha();
        beam_width_ = server.beam_width();
        level0_count_ = server.level0_count();
        auto l0 = server.level0_entries();
        level0_entries_.assign(l0.begin(), l0.end());

        if (rng_seed == 0) {
            rng_ = crypto::ChaCha20Rng();
        } else {
            crypto::Key256 sk{};
            std::memcpy(sk.data(), &rng_seed, 8);
            rng_ = crypto::ChaCha20Rng(sk, 7);
        }

        level_branching_.resize(server.num_pir_levels());
        level_num_blocks_.resize(server.num_pir_levels());
        level_clients_.resize(server.num_pir_levels());

        for (size_t i = 0; i < server.num_pir_levels(); ++i) {
            level_branching_[i] = server.level_branching(i);
            level_num_blocks_[i] = server.level_server(i).meta().num_blocks;
            level_clients_[i].preprocess(server.level_server(i), mac_key, rng_);
        }
    }

    void apply_delta_patch(size_t level_idx, const pbc::PbcLevelServer::PatchDeltas& deltas) {
        level_clients_.at(level_idx).apply_delta_patch(deltas);
    }

    // Algorithm 1: Single-Query Private Vector Search
    [[nodiscard]] std::vector<SearchResult> search(
        const SprintServer& server,
        std::span<const float> raw_query,
        uint32_t top_k,
        SearchTimings* timings = nullptr,
        uint32_t max_rounds = 0) {
        std::vector<std::span<const float>> batch{raw_query};
        auto all = search_batch(server, batch, top_k, timings, max_rounds);
        return std::move(all[0]);
    }

    // Algorithm 4: Batched Multi-Query Private Vector Search
    // Shared beam uses unit-normalized queries to prevent norm-hijacking;
    // Per-query output queues use exact raw inner products + global_vec_id deduplication.
    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        const SprintServer& server,
        const std::vector<std::span<const float>>& raw_queries,
        uint32_t top_k,
        SearchTimings* timings = nullptr,
        uint32_t max_rounds = 0) {
        if (raw_queries.empty()) return {};
        const size_t m = raw_queries.size();

        const auto t_client_start = std::chrono::steady_clock::now();

        // Transform all m queries + build unit-normalized copies for fair shared-beam scoring
        std::vector<std::vector<float>> q_exact(m);
        std::vector<std::vector<float>> q_beam(m);
        std::vector<float> q_exact_sum(m, 0.0f);
        std::vector<float> q_beam_sum(m, 0.0f);

        for (size_t j = 0; j < m; ++j) {
            q_exact[j] = transform_query(raw_queries[j]);
            q_exact_sum[j] = simd::vec_sum(q_exact[j].data(), layout_.internal_dim);

            q_beam[j] = q_exact[j];
            const float norm = std::sqrt(simd::l2_norm_sq(q_beam[j].data(), layout_.internal_dim));
            if (norm > 1e-12f) {
                const float inv = 1.0f / norm;
                for (float& x : q_beam[j]) x *= inv;
            }
            q_beam_sum[j] = simd::vec_sum(q_beam[j].data(), layout_.internal_dim);
        }

        // Per-query deduplicated result maps: global_id -> best exact score
        std::vector<std::unordered_map<uint64_t, float>> q_results(m);
        for (auto& mp : q_results) mp.reserve(256);

        // Per-query beam candidate lists keyed by unique tree node index within current level
        // Enables exact Algorithm 1 for m==1 and Fair Round-Robin Beam Allocation for m>1
        std::vector<std::vector<std::pair<float, uint32_t>>> per_q_beam(m);
        for (auto& v : per_q_beam) v.reserve(level0_count_);

        // Level 0 local evaluation (cached on client)
        for (uint32_t node_idx = 0; node_idx < level0_count_; ++node_idx) {
            const uint8_t* entry = level0_entries_.data() + static_cast<size_t>(node_idx) * layout_.entry_bytes;
            for (size_t j = 0; j < m; ++j) {
                uint64_t gid = 0;
                const float exact_s = index::score_vector_entry(entry, layout_, q_exact[j].data(), q_exact_sum[j], gid);
                auto [it, inserted] = q_results[j].emplace(gid, exact_s);
                if (!inserted && exact_s > it->second) it->second = exact_s;

                const float beam_s = (m == 1)
                                         ? exact_s
                                         : index::score_vector_entry(entry, layout_, q_beam[j].data(), q_beam_sum[j], gid);
                per_q_beam[j].push_back({beam_s, node_idx});
            }
        }

        const size_t total_rounds = (max_rounds == 0)
                                        ? level_clients_.size()
                                        : std::min<size_t>(max_rounds, level_clients_.size());

        double server_ms = 0.0;
        double serdes_ms = 0.0;
        size_t upload_bytes = 0;
        size_t download_bytes = 0;
        double client_accum_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - t_client_start)
                                     .count();

        // Multi-round PIR traversal (Levels 1 .. total_rounds)
        for (size_t lv = 0; lv < total_rounds; ++lv) {
            const auto tc0 = std::chrono::steady_clock::now();

            const uint32_t num_blocks = level_num_blocks_[lv];
            const uint32_t w_target = std::min(beam_width_, num_blocks);

            // Select top-w_target unique parent node indices (exact top-w for m==1,
            // fair round-robin across queries for m>1 to prevent norm/cluster hijacking)
            std::vector<uint32_t> parent_blocks;
            parent_blocks.reserve(w_target);
            std::unordered_set<uint32_t> picked;
            picked.reserve(w_target * 2);

            for (size_t j = 0; j < m; ++j) {
                auto& cand = per_q_beam[j];
                const size_t keep = std::min<size_t>(w_target, cand.size());
                std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                cand.resize(keep);
            }
            std::vector<size_t> cursor(m, 0);
            bool progress = true;
            while (parent_blocks.size() < w_target && progress) {
                progress = false;
                for (size_t j = 0; j < m && parent_blocks.size() < w_target; ++j) {
                    auto& cand = per_q_beam[j];
                    while (cursor[j] < cand.size()) {
                        const uint32_t node_idx = cand[cursor[j]++].second;
                        if (node_idx < num_blocks && picked.insert(node_idx).second) {
                            parent_blocks.push_back(node_idx);
                            progress = true;
                            break;
                        }
                    }
                }
            }
            // Strict Fixed-w Dummy Padding: always request exactly w_target distinct valid blocks
            uint32_t pad_idx = 0;
            while (parent_blocks.size() < w_target && pad_idx < num_blocks) {
                if (picked.insert(pad_idx).second) {
                    parent_blocks.push_back(pad_idx);
                }
                ++pad_idx;
            }

            // Build oblivious PBC-PIR batch query
            auto [batch_q, batch_st] = level_clients_[lv].make_batch_query(parent_blocks, rng_);
            const auto tc1 = std::chrono::steady_clock::now();
            client_accum_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

            // Zero-copy wire serialization
            const auto ts0 = std::chrono::steady_clock::now();
            auto q_bytes = batch_q.to_bytes();
            const auto ts1 = std::chrono::steady_clock::now();
            serdes_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            upload_bytes += q_bytes.size();

            // Server execution
            auto resp_bytes = server.answer_level_wire(lv, q_bytes, &server_ms, &serdes_ms);
            download_bytes += resp_bytes.size();

            // Zero-copy wire deserialization
            const auto ts2 = std::chrono::steady_clock::now();
            auto batch_resp = pbc::PbcBatchResponse::from_bytes(resp_bytes);
            const auto ts3 = std::chrono::steady_clock::now();
            serdes_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();

            // Decode, MAC-verify, unpack siblings, and score locally
            const auto tc2 = std::chrono::steady_clock::now();
            auto decoded_blocks = level_clients_[lv].decode_batch(batch_resp, batch_st);

            const uint32_t b_l = level_branching_[lv];
            for (auto& v : per_q_beam) {
                v.clear();
                v.reserve(parent_blocks.size() * b_l);
            }

            for (size_t pi = 0; pi < parent_blocks.size(); ++pi) {
                const auto& blk = decoded_blocks[pi];
                if (blk.empty()) continue;
                const uint32_t parent_idx = parent_blocks[pi];

                for (uint32_t s = 0; s < b_l; ++s) {
                    const uint8_t* entry = blk.data() + static_cast<size_t>(s) * layout_.entry_bytes;
                    const uint32_t child_node_idx = parent_idx * b_l + s;

                    for (size_t j = 0; j < m; ++j) {
                        uint64_t gid = 0;
                        const float exact_s = index::score_vector_entry(entry, layout_, q_exact[j].data(), q_exact_sum[j], gid);
                        auto [it, inserted] = q_results[j].emplace(gid, exact_s);
                        if (!inserted && exact_s > it->second) it->second = exact_s;

                        const float beam_s = (m == 1)
                                                 ? exact_s
                                                 : index::score_vector_entry(entry, layout_, q_beam[j].data(), q_beam_sum[j], gid);
                        per_q_beam[j].push_back({beam_s, child_node_idx});
                    }
                }
            }
            const auto tc3 = std::chrono::steady_clock::now();
            client_accum_ms += std::chrono::duration<double, std::milli>(tc3 - tc2).count();
        }

        // Extract top-k deduplicated results per query
        const auto tc_end0 = std::chrono::steady_clock::now();
        std::vector<std::vector<SearchResult>> final_results(m);
        for (size_t j = 0; j < m; ++j) {
            auto& res = final_results[j];
            res.reserve(q_results[j].size());
            for (const auto& [gid, sc] : q_results[j]) {
                res.push_back({gid, sc});
            }
            const size_t k_out = std::min<size_t>(top_k, res.size());
            std::partial_sort(res.begin(), res.begin() + k_out, res.end(),
                              [](const SearchResult& a, const SearchResult& b) {
                                  return (a.score != b.score) ? (a.score > b.score) : (a.global_id < b.global_id);
                              });
            res.resize(k_out);
        }
        client_accum_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - tc_end0)
                               .count();

        if (timings) {
            timings->server_ms = server_ms;
            timings->client_ms = client_accum_ms;
            timings->serdes_ms = serdes_ms;
            timings->upload_bytes = upload_bytes;
            timings->download_bytes = download_bytes;
            timings->rounds = static_cast<uint32_t>(total_rounds);
        }
        return final_results;
    }

private:
    [[nodiscard]] std::vector<float> transform_query(std::span<const float> raw_q) const {
        if (raw_q.size() != config_.dim) {
            throw std::invalid_argument("SprintClient: query dimension mismatch");
        }
        for (float x : raw_q) {
            if (!std::isfinite(x)) throw std::invalid_argument("SprintClient: query contains NaN/Inf");
        }
        std::vector<float> q(layout_.internal_dim, 0.0f);
        std::memcpy(q.data(), raw_q.data(), config_.dim * sizeof(float));
        if (config_.metric == index::Metric::Cosine) {
            const float n = std::sqrt(simd::l2_norm_sq(q.data(), config_.dim));
            if (n > 1e-12f) {
                const float inv = 1.0f / n;
                for (uint32_t j = 0; j < config_.dim; ++j) q[j] *= inv;
            }
        }
        return q;
    }

    index::IndexConfig config_{};
    index::VectorLayout layout_{};
    float l2_alpha_ = 0.0f;
    uint32_t beam_width_ = 4;
    uint32_t level0_count_ = 0;
    simd::AlignedBytes level0_entries_;
    std::vector<uint32_t> level_branching_;
    std::vector<uint32_t> level_num_blocks_;
    std::vector<pbc::PbcLevelClient> level_clients_;
    crypto::ChaCha20Rng rng_;
};

}  // namespace nibblx::sprint
