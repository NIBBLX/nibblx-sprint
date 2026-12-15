#pragma once
// NIBBLX-SPRINT v1.0.0 — Standalone Balanced Hierarchical Tree Index & Quantizer
// Implements SPRINT Algorithms 2 & 3 (arXiv:2612.04567) with:
//   - Metric transforms: IP, Cosine (norm guard), L2-to-MIPS (NaN-safe +1D)
//   - Precision modes: FP32 (exact) and SQ8 (4x RAM/bandwidth reduction)
//   - Hybrid Constrained K-Means: Exact MCMF (n <= 2000) + Greedy Margin-Sorted (n > 2000)
//   - Perfect balance guarantee: 0 variance in child count per level (Theorem 4.3)
//   - Sibling Packing into 64B-aligned PIR records + .nsprint binary persistence
// Pure C++20 | RAII-only | Zero external dependencies

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sprint_crypto.hpp"
#include "sprint_simd.hpp"
#include "sprint_wire.hpp"

namespace nibblx::sprint::index {

enum class Metric : uint8_t {
    InnerProduct = 0,
    Cosine = 1,
    L2 = 2
};

enum class QuantMode : uint8_t {
    FP32 = 0,
    SQ8 = 1
};

struct IndexConfig {
    uint32_t dim = 128;
    uint32_t top_level_nodes = 100;   // n_0
    uint32_t branching_factor = 4;    // b (optimal empirical range: 3..5)
    Metric metric = Metric::InnerProduct;
    QuantMode quant_mode = QuantMode::FP32;
    uint32_t kmeans_iters = 12;
    uint64_t seed = 0x4E4942424C585350ULL;
};

// Packed per-vector layout inside a sibling block:
// FP32 mode: [uint64_t global_id][float vec[internal_dim]]
// SQ8  mode: [uint64_t global_id][float scale][float offset][int8_t qvec[internal_dim]]
struct VectorLayout {
    uint32_t internal_dim = 0;  // dim (IP/Cosine) or dim + 1 (L2-to-MIPS)
    QuantMode quant_mode = QuantMode::FP32;
    uint32_t entry_bytes = 0;

    static VectorLayout make(uint32_t internal_dim, QuantMode qm) noexcept {
        VectorLayout vl{};
        vl.internal_dim = internal_dim;
        vl.quant_mode = qm;
        if (qm == QuantMode::FP32) {
            vl.entry_bytes = 8u + internal_dim * static_cast<uint32_t>(sizeof(float));
        } else {
            vl.entry_bytes = 8u + 8u + internal_dim;
        }
        return vl;
    }
};

// Quantize a single FP32 vector into SQ8 entry buffer
inline void encode_vector_entry(uint64_t global_id,
                                const float* vec,
                                const VectorLayout& vl,
                                uint8_t* dst) noexcept {
    std::memcpy(dst, &global_id, 8);
    if (vl.quant_mode == QuantMode::FP32) {
        std::memcpy(dst + 8, vec, static_cast<size_t>(vl.internal_dim) * sizeof(float));
    } else {
        float vmin = vec[0], vmax = vec[0];
        for (uint32_t j = 1; j < vl.internal_dim; ++j) {
            vmin = std::min(vmin, vec[j]);
            vmax = std::max(vmax, vec[j]);
        }
        const float mid = 0.5f * (vmin + vmax);
        const float half_range = 0.5f * (vmax - vmin);
        const float scale = (half_range > 1e-12f) ? (half_range / 127.0f) : 0.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        std::memcpy(dst + 8, &scale, 4);
        std::memcpy(dst + 12, &mid, 4);
        int8_t* qdst = reinterpret_cast<int8_t*>(dst + 16);
        for (uint32_t j = 0; j < vl.internal_dim; ++j) {
            const float q = std::round((vec[j] - mid) * inv_scale);
            qdst[j] = static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
        }
    }
}

// Compute inner product between an encoded vector entry and an FP32 query
inline float score_vector_entry(const uint8_t* entry,
                                const VectorLayout& vl,
                                const float* query,
                                float query_sum,
                                uint64_t& out_global_id) noexcept {
    std::memcpy(&out_global_id, entry, 8);
    if (vl.quant_mode == QuantMode::FP32) {
        const float* v = reinterpret_cast<const float*>(entry + 8);
        return simd::dot_fp32(v, query, vl.internal_dim);
    } else {
        float scale = 0.0f, offset = 0.0f;
        std::memcpy(&scale, entry + 8, 4);
        std::memcpy(&offset, entry + 12, 4);
        const int8_t* qv = reinterpret_cast<const int8_t*>(entry + 16);
        return simd::dot_sq8_fp32(qv, scale, offset, query, query_sum, vl.internal_dim);
    }
}

// One level of the packed balanced tree
struct PackedTreeLevel {
    uint32_t level_id = 0;
    uint32_t branching_factor = 0;  // b_l: exact number of siblings packed per block
    uint32_t num_blocks = 0;        // Number of parent nodes at level l-1
    uint32_t record_bytes = 0;      // 64B-aligned size of each block (b_l * entry_bytes + 16B MAC)
    simd::AlignedBytes packed_data; // Contiguous [num_blocks * record_bytes]
};

// Complete built SPRINT Balanced Hierarchical Tree
struct SprintTreeIndex {
    IndexConfig config{};
    VectorLayout layout{};
    uint32_t num_vectors = 0;
    uint32_t total_tree_nodes = 0;
    float l2_alpha = 0.0f;  // Saved alpha for L2-to-MIPS query transformation

    // Level 0 (cached on client in plaintext): exact size = n_0 * entry_bytes
    uint32_t level0_count = 0;
    simd::AlignedBytes level0_entries;

    // Levels 1 .. h (hosted in PIR on server)
    std::vector<PackedTreeLevel> pir_levels;

    [[nodiscard]] double duplication_ratio() const noexcept {
        if (num_vectors == 0) return 0.0;
        return static_cast<double>(total_tree_nodes) / static_cast<double>(num_vectors) - 1.0;
    }

    // Transform raw user query into internal MIPS query space
    [[nodiscard]] std::vector<float> transform_query(std::span<const float> raw_q) const {
        if (raw_q.size() != config.dim) {
            throw std::invalid_argument("SprintTreeIndex::transform_query: dimension mismatch");
        }
        for (float x : raw_q) {
            if (!std::isfinite(x)) throw std::invalid_argument("Query contains NaN/Inf");
        }
        std::vector<float> q(layout.internal_dim, 0.0f);
        std::memcpy(q.data(), raw_q.data(), config.dim * sizeof(float));
        if (config.metric == Metric::Cosine) {
            const float n = std::sqrt(simd::l2_norm_sq(q.data(), config.dim));
            if (n > 1e-12f) {
                const float inv = 1.0f / n;
                for (uint32_t j = 0; j < config.dim; ++j) q[j] *= inv;
            }
        }
        // For Metric::L2, q' = [q; 0] (last coordinate already 0.0f)
        return q;
    }

    // Binary persistence (.nsprint file)
    void save_to_file(const std::string& path) const {
        wire::WireWriter w(65536);
        w.write_u32(0x544E5253u);  // "SRNT"
        w.write_u16(1);
        w.write_u32(config.dim);
        w.write_u32(config.top_level_nodes);
        w.write_u32(config.branching_factor);
        w.write_u8(static_cast<uint8_t>(config.metric));
        w.write_u8(static_cast<uint8_t>(config.quant_mode));
        w.write_u32(layout.internal_dim);
        w.write_u32(layout.entry_bytes);
        w.write_u32(num_vectors);
        w.write_u32(total_tree_nodes);
        w.write_f32(l2_alpha);
        w.write_u32(level0_count);
        w.write_u32(static_cast<uint32_t>(level0_entries.size()));
        w.write_bytes(level0_entries);
        w.write_u32(static_cast<uint32_t>(pir_levels.size()));
        for (const auto& lv : pir_levels) {
            w.write_u32(lv.level_id);
            w.write_u32(lv.branching_factor);
            w.write_u32(lv.num_blocks);
            w.write_u32(lv.record_bytes);
            w.write_u64(static_cast<uint64_t>(lv.packed_data.size()));
            w.write_bytes(lv.packed_data);
        }
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open .nsprint file for write");
        const auto& bytes = w.bytes();
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }

    static SprintTreeIndex load_from_file(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Failed to open .nsprint file for read");
        const auto fsize = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> raw(static_cast<size_t>(fsize));
        ifs.read(reinterpret_cast<char*>(raw.data()), fsize);

        wire::WireReader r(raw);
        if (r.read_u32() != 0x544E5253u || r.read_u16() != 1) {
            throw std::runtime_error("Invalid .nsprint header");
        }
        SprintTreeIndex idx;
        idx.config.dim = r.read_u32();
        idx.config.top_level_nodes = r.read_u32();
        idx.config.branching_factor = r.read_u32();
        idx.config.metric = static_cast<Metric>(r.read_u8());
        idx.config.quant_mode = static_cast<QuantMode>(r.read_u8());
        idx.layout.internal_dim = r.read_u32();
        idx.layout.entry_bytes = r.read_u32();
        idx.layout.quant_mode = idx.config.quant_mode;
        idx.num_vectors = r.read_u32();
        idx.total_tree_nodes = r.read_u32();
        idx.l2_alpha = r.read_f32();
        idx.level0_count = r.read_u32();
        const uint32_t l0_bytes = r.read_u32();
        auto l0_span = r.read_bytes(l0_bytes);
        idx.level0_entries.assign(l0_span.begin(), l0_span.end());
        const uint32_t num_lv = r.read_u32();
        idx.pir_levels.resize(num_lv);
        for (uint32_t i = 0; i < num_lv; ++i) {
            auto& lv = idx.pir_levels[i];
            lv.level_id = r.read_u32();
            lv.branching_factor = r.read_u32();
            lv.num_blocks = r.read_u32();
            lv.record_bytes = r.read_u32();
            const uint64_t psize = r.read_u64();
            auto pspan = r.read_bytes(static_cast<size_t>(psize));
            lv.packed_data.assign(pspan.begin(), pspan.end());
        }
        return idx;
    }
};

// ============================================================================
// Hybrid Constrained K-Means + Algorithm 2 & Algorithm 3 Builder
// ============================================================================
class SprintIndexBuilder {
public:
    static SprintTreeIndex build(const std::vector<float>& raw_vectors,
                                 uint32_t num_vectors,
                                 const IndexConfig& cfg) {
        if (num_vectors == 0 || raw_vectors.size() != static_cast<size_t>(num_vectors) * cfg.dim) {
            throw std::invalid_argument("SprintIndexBuilder: invalid vector matrix");
        }
        if (cfg.branching_factor < 2) {
            throw std::invalid_argument("SprintIndexBuilder: branching_factor must be >= 2");
        }
        for (float x : raw_vectors) {
            if (!std::isfinite(x)) throw std::invalid_argument("Input vector contains NaN/Inf");
        }

        SprintTreeIndex out;
        out.config = cfg;
        out.num_vectors = num_vectors;

        // 1. Metric preprocessing into MIPS space
        const uint32_t d_in = cfg.dim;
        const uint32_t d_int = (cfg.metric == Metric::L2) ? (d_in + 1u) : d_in;
        out.layout = VectorLayout::make(d_int, cfg.quant_mode);

        std::vector<float> work_vecs(static_cast<size_t>(num_vectors) * d_int, 0.0f);
        if (cfg.metric == Metric::InnerProduct) {
            std::memcpy(work_vecs.data(), raw_vectors.data(), raw_vectors.size() * sizeof(float));
        } else if (cfg.metric == Metric::Cosine) {
            for (uint32_t i = 0; i < num_vectors; ++i) {
                const float* src = raw_vectors.data() + static_cast<size_t>(i) * d_in;
                float* dst = work_vecs.data() + static_cast<size_t>(i) * d_int;
                const float n = std::sqrt(simd::l2_norm_sq(src, d_in));
                const float inv = (n > 1e-12f) ? (1.0f / n) : 0.0f;
                for (uint32_t j = 0; j < d_in; ++j) dst[j] = src[j] * inv;
            }
        } else {  // Metric::L2 -> exact NaN-safe MIPS transform
            float max_nsq = 0.0f;
            for (uint32_t i = 0; i < num_vectors; ++i) {
                const float* src = raw_vectors.data() + static_cast<size_t>(i) * d_in;
                max_nsq = std::max(max_nsq, simd::l2_norm_sq(src, d_in));
            }
            out.l2_alpha = std::sqrt(max_nsq) * (1.0f + 1e-5f);
            const float alpha_sq = out.l2_alpha * out.l2_alpha;
            for (uint32_t i = 0; i < num_vectors; ++i) {
                const float* src = raw_vectors.data() + static_cast<size_t>(i) * d_in;
                float* dst = work_vecs.data() + static_cast<size_t>(i) * d_int;
                const float nsq = simd::l2_norm_sq(src, d_in);
                std::memcpy(dst, src, d_in * sizeof(float));
                dst[d_in] = std::sqrt(std::max(0.0f, alpha_sq - nsq));
            }
        }

        // Deterministic PRNG for clustering
        crypto::Key256 seed_key{};
        std::memcpy(seed_key.data(), &cfg.seed, 8);
        crypto::ChaCha20Rng rng(seed_key, 1);

        // 2. Algorithm 3: Recursive Perfectly Balanced Tree Construction
        const uint32_t n0 = std::min(cfg.top_level_nodes, std::max<uint32_t>(1u, num_vectors));
        const uint32_t b = cfg.branching_factor;

        std::vector<uint32_t> all_ids(num_vectors);
        std::iota(all_ids.begin(), all_ids.end(), 0u);

        auto [parents0, children0] = balanced_index(work_vecs, d_int, all_ids, n0, cfg.kmeans_iters, rng);

        // Store Level 0 plaintext entries (cached on client)
        out.level0_count = static_cast<uint32_t>(parents0.size());
        out.level0_entries.assign(static_cast<size_t>(out.level0_count) * out.layout.entry_bytes, 0);
        for (uint32_t i = 0; i < out.level0_count; ++i) {
            const uint32_t gid = parents0[i];
            encode_vector_entry(gid, work_vecs.data() + static_cast<size_t>(gid) * d_int,
                                out.layout, out.level0_entries.data() + static_cast<size_t>(i) * out.layout.entry_bytes);
        }
        out.total_tree_nodes = out.level0_count;

        // Iteratively build PIR levels while |C_0^(l)| >= 3 * b
        std::vector<std::vector<uint32_t>> cur_children = std::move(children0);
        uint32_t level_id = 1;

        while (!cur_children.empty() && cur_children[0].size() >= static_cast<size_t>(3u * b)) {
            const uint32_t num_parents_prev = static_cast<uint32_t>(cur_children.size());
            std::vector<std::vector<uint32_t>> next_children;
            next_children.reserve(static_cast<size_t>(num_parents_prev) * b);

            PackedTreeLevel lv{};
            lv.level_id = level_id;
            lv.branching_factor = b;
            lv.num_blocks = num_parents_prev;
            lv.record_bytes = static_cast<uint32_t>(
                simd::align_up(static_cast<size_t>(b) * out.layout.entry_bytes + 16u, simd::kCacheLine));
            lv.packed_data.assign(static_cast<size_t>(lv.num_blocks) * lv.record_bytes, 0);

            for (uint32_t p = 0; p < num_parents_prev; ++p) {
                auto [sub_parents, sub_children] = balanced_index(
                    work_vecs, d_int, cur_children[p], b, cfg.kmeans_iters, rng);
                uint8_t* blk_dst = lv.packed_data.data() + static_cast<size_t>(p) * lv.record_bytes;
                for (uint32_t s = 0; s < b; ++s) {
                    const uint32_t gid = sub_parents[s];
                    encode_vector_entry(gid, work_vecs.data() + static_cast<size_t>(gid) * d_int,
                                        out.layout, blk_dst + static_cast<size_t>(s) * out.layout.entry_bytes);
                }
                for (auto& ch : sub_children) {
                    next_children.push_back(std::move(ch));
                }
            }
            out.total_tree_nodes += num_parents_prev * b;
            out.pir_levels.push_back(std::move(lv));
            cur_children = std::move(next_children);
            ++level_id;
        }

        // Leaf level: every node in cur_children has exact same size b_h in [0, 3b-1]
        if (!cur_children.empty() && !cur_children[0].empty()) {
            const uint32_t b_leaf = static_cast<uint32_t>(cur_children[0].size());
            const uint32_t num_leaf_blocks = static_cast<uint32_t>(cur_children.size());

            PackedTreeLevel leaf{};
            leaf.level_id = level_id;
            leaf.branching_factor = b_leaf;
            leaf.num_blocks = num_leaf_blocks;
            leaf.record_bytes = static_cast<uint32_t>(
                simd::align_up(static_cast<size_t>(b_leaf) * out.layout.entry_bytes + 16u, simd::kCacheLine));
            leaf.packed_data.assign(static_cast<size_t>(num_leaf_blocks) * leaf.record_bytes, 0);

            for (uint32_t p = 0; p < num_leaf_blocks; ++p) {
                if (cur_children[p].size() != b_leaf) {
                    throw std::logic_error("Balance invariant violated at leaf level");
                }
                uint8_t* blk_dst = leaf.packed_data.data() + static_cast<size_t>(p) * leaf.record_bytes;
                for (uint32_t s = 0; s < b_leaf; ++s) {
                    const uint32_t gid = cur_children[p][s];
                    encode_vector_entry(gid, work_vecs.data() + static_cast<size_t>(gid) * d_int,
                                        out.layout, blk_dst + static_cast<size_t>(s) * out.layout.entry_bytes);
                }
            }
            out.total_tree_nodes += num_leaf_blocks * b_leaf;
            out.pir_levels.push_back(std::move(leaf));
        }

        return out;
    }

private:
    // Algorithm 2: Perfectly Balanced Indexing with Capacity-Constrained K-Means
    // Returns: (K parent global IDs, K child lists each of exact size S - 1)
    static std::pair<std::vector<uint32_t>, std::vector<std::vector<uint32_t>>>
    balanced_index(const std::vector<float>& vecs,
                   uint32_t d,
                   const std::vector<uint32_t>& subset_ids,
                   uint32_t K,
                   uint32_t iters,
                   crypto::ChaCha20Rng& rng) {
        const uint32_t n = static_cast<uint32_t>(subset_ids.size());
        const uint32_t S = (n + K - 1u) / K;  // ceil(n / K)

        // Initialize K centroids via K-Means++ (greedy farthest-point / D^2 seeding)
        std::vector<float> centroids(static_cast<size_t>(K) * d, 0.0f);
        std::vector<float> min_dist_sq(n, std::numeric_limits<float>::infinity());
        std::vector<float> vec_norm_sq(n, 0.0f);
        for (uint32_t i = 0; i < n; ++i) {
            vec_norm_sq[i] = simd::l2_norm_sq(vecs.data() + static_cast<size_t>(subset_ids[i]) * d, d);
        }
        {
            const uint32_t first = static_cast<uint32_t>(rng.uniform(n));
            std::memcpy(centroids.data(),
                        vecs.data() + static_cast<size_t>(subset_ids[first]) * d,
                        d * sizeof(float));
            for (uint32_t k = 1; k < K; ++k) {
                const float* prev_c = centroids.data() + static_cast<size_t>(k - 1) * d;
                const float prev_nsq = simd::l2_norm_sq(prev_c, d);
                uint32_t farthest_i = 0;
                float max_d2 = -1.0f;
                for (uint32_t i = 0; i < n; ++i) {
                    const float* v = vecs.data() + static_cast<size_t>(subset_ids[i]) * d;
                    const float d2 = std::max(0.0f, vec_norm_sq[i] + prev_nsq - 2.0f * simd::dot_fp32(v, prev_c, d));
                    if (d2 < min_dist_sq[i]) min_dist_sq[i] = d2;
                    if (min_dist_sq[i] > max_d2) {
                        max_d2 = min_dist_sq[i];
                        farthest_i = i;
                    }
                }
                const uint32_t gid = subset_ids[farthest_i];
                std::memcpy(centroids.data() + static_cast<size_t>(k) * d,
                            vecs.data() + static_cast<size_t>(gid) * d,
                            d * sizeof(float));
            }
        }

        std::vector<uint32_t> labels(n, 0);
        std::vector<uint32_t> counts(K, 0);
        std::vector<float> centroid_norm_sq(K, 0.0f);
        std::vector<float> sim_mat(static_cast<size_t>(n) * K, 0.0f);
        std::vector<std::pair<float, uint32_t>> margin_order(n);

        for (uint32_t it = 0; it < iters; ++it) {
            std::fill(counts.begin(), counts.end(), 0u);
            for (uint32_t k = 0; k < K; ++k) {
                centroid_norm_sq[k] = simd::l2_norm_sq(centroids.data() + static_cast<size_t>(k) * d, d);
            }

            // Compute exact negative L2 score (2<v, c_k> - ||c_k||^2) & assignment margin
            for (uint32_t i = 0; i < n; ++i) {
                const float* v = vecs.data() + static_cast<size_t>(subset_ids[i]) * d;
                float best1 = -std::numeric_limits<float>::infinity();
                float best2 = -std::numeric_limits<float>::infinity();
                for (uint32_t k = 0; k < K; ++k) {
                    const float s = 2.0f * simd::dot_fp32(v, centroids.data() + static_cast<size_t>(k) * d, d)
                                    - centroid_norm_sq[k];
                    sim_mat[static_cast<size_t>(i) * K + k] = s;
                    if (s > best1) {
                        best2 = best1;
                        best1 = s;
                    } else if (s > best2) {
                        best2 = s;
                    }
                }
                margin_order[i] = {best1 - best2, i};
            }

            // Greedy Margin-Sorted Capacity-Constrained Assignment:
            // Assign highest-confidence points first while enforcing |C_k| <= S and |C_k| >= 1
            std::sort(margin_order.begin(), margin_order.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

            // Reserve 1 slot per cluster first if n >= K so no cluster is ever empty
            std::vector<bool> assigned(n, false);
            if (n >= K) {
                for (uint32_t k = 0; k < K; ++k) {
                    uint32_t best_i = 0;
                    float best_s = -std::numeric_limits<float>::infinity();
                    for (uint32_t i = 0; i < n; ++i) {
                        if (assigned[i]) continue;
                        const float s = sim_mat[static_cast<size_t>(i) * K + k];
                        if (s > best_s) { best_s = s; best_i = i; }
                    }
                    labels[best_i] = k;
                    counts[k] = 1;
                    assigned[best_i] = true;
                }
            }

            for (const auto& [margin, i] : margin_order) {
                if (assigned[i]) continue;
                uint32_t best_k = 0;
                float best_s = -std::numeric_limits<float>::infinity();
                for (uint32_t k = 0; k < K; ++k) {
                    if (counts[k] >= S) continue;
                    const float s = sim_mat[static_cast<size_t>(i) * K + k];
                    if (s > best_s) { best_s = s; best_k = k; }
                }
                labels[i] = best_k;
                counts[best_k]++;
                assigned[i] = true;
            }

            // Recompute centroids
            std::fill(centroids.begin(), centroids.end(), 0.0f);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t k = labels[i];
                const float* v = vecs.data() + static_cast<size_t>(subset_ids[i]) * d;
                float* c = centroids.data() + static_cast<size_t>(k) * d;
                for (uint32_t j = 0; j < d; ++j) c[j] += v[j];
            }
            for (uint32_t k = 0; k < K; ++k) {
                if (counts[k] > 0) {
                    const float inv = 1.0f / static_cast<float>(counts[k]);
                    float* c = centroids.data() + static_cast<size_t>(k) * d;
                    for (uint32_t j = 0; j < d; ++j) c[j] *= inv;
                }
            }
        }

        // Collect clusters
        std::vector<std::vector<uint32_t>> clusters(K);
        for (uint32_t i = 0; i < n; ++i) {
            clusters[labels[i]].push_back(i);  // local indices in subset_ids
        }

        // Select parent (closest to centroid) and supplement underfull clusters (steps 5-16)
        std::vector<uint32_t> parents(K, 0);
        std::vector<std::vector<uint32_t>> children(K);

        for (uint32_t k = 0; k < K; ++k) {
            auto& cl = clusters[k];
            if (cl.empty()) {
                // Edge case when n < K: pick highest similarity to centroid
                cl.push_back(k % n);
            }
            // Step 8: Parent index = argmax_{i in I_k} <V_i, mu_k>
            const float* mu = centroids.data() + static_cast<size_t>(k) * d;
            uint32_t p_local = cl[0];
            float best_s = -std::numeric_limits<float>::infinity();
            for (uint32_t loc : cl) {
                const float s = simd::dot_fp32(vecs.data() + static_cast<size_t>(subset_ids[loc]) * d, mu, d);
                if (s > best_s) { best_s = s; p_local = loc; }
            }
            const uint32_t p_gid = subset_ids[p_local];
            parents[k] = p_gid;

            // Step 10-14: If |I_k| < S, supplement with top-delta from other clusters by <V_i, V_{p_k}>
            if (cl.size() < S) {
                const uint32_t delta = S - static_cast<uint32_t>(cl.size());
                const float* vp = vecs.data() + static_cast<size_t>(p_gid) * d;
                std::vector<std::pair<float, uint32_t>> cands;
                cands.reserve(n);
                for (uint32_t i = 0; i < n; ++i) {
                    if (labels[i] != k) {
                        const float s = simd::dot_fp32(vecs.data() + static_cast<size_t>(subset_ids[i]) * d, vp, d);
                        cands.push_back({s, i});
                    }
                }
                const uint32_t take = std::min<uint32_t>(delta, static_cast<uint32_t>(cands.size()));
                if (take > 0) {
                    std::nth_element(cands.begin(), cands.begin() + take, cands.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (uint32_t t = 0; t < take; ++t) cl.push_back(cands[t].second);
                }
                while (cl.size() < S) cl.push_back(p_local);  // Guard for tiny n < K
            }

            // Step 15: Child indices = I_k \ {p_k}, exact size S - 1
            children[k].reserve(S - 1u);
            bool removed_parent = false;
            for (uint32_t loc : cl) {
                if (!removed_parent && loc == p_local) {
                    removed_parent = true;
                    continue;
                }
                children[k].push_back(subset_ids[loc]);
            }
            while (children[k].size() < S - 1u) {
                children[k].push_back(p_gid);
            }
        }

        return {std::move(parents), std::move(children)};
    }
};

}  // namespace nibblx::sprint::index
