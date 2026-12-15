// NIBBLX-SPRINT v1.0.0 — Full 6-Gate Verification Suite
// Brand: NIBBLX · 4 BITS (0xNB) — "Own Every Bit."

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "nibblx_sprint/sprint_engine.hpp"

using namespace nibblx::sprint;

namespace {

// Generate realistic clustered Gaussian embeddings (mimics real RAG/image embedding geometry)
std::vector<float> make_clustered_dataset(uint32_t n, uint32_t dim, uint32_t num_clusters, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> center_dist(0.0f, 1.0f);
    std::normal_distribution<float> noise_dist(0.0f, 0.08f);

    std::vector<float> centers(static_cast<size_t>(num_clusters) * dim);
    for (uint32_t c = 0; c < num_clusters; ++c) {
        float* cp = centers.data() + static_cast<size_t>(c) * dim;
        for (uint32_t j = 0; j < dim; ++j) cp[j] = center_dist(rng);
        float norm = std::sqrt(simd::l2_norm_sq(cp, dim));
        if (norm > 1e-6f) {
            for (uint32_t j = 0; j < dim; ++j) cp[j] /= norm;
        }
    }

    std::vector<float> data(static_cast<size_t>(n) * dim);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t c = i % num_clusters;
        const float* cp = centers.data() + static_cast<size_t>(c) * dim;
        float* vp = data.data() + static_cast<size_t>(i) * dim;
        for (uint32_t j = 0; j < dim; ++j) vp[j] = cp[j] + noise_dist(rng);
        float norm = std::sqrt(simd::l2_norm_sq(vp, dim));
        if (norm > 1e-6f) {
            for (uint32_t j = 0; j < dim; ++j) vp[j] /= norm;
        }
    }
    return data;
}

std::vector<uint64_t> brute_force_topk(const std::vector<float>& db,
                                       uint32_t n,
                                       uint32_t dim,
                                       std::span<const float> query,
                                       index::Metric metric,
                                       uint32_t k) {
    std::vector<std::pair<float, uint64_t>> scores;
    scores.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        const float* v = db.data() + static_cast<size_t>(i) * dim;
        float sc = 0.0f;
        if (metric == index::Metric::L2) {
            float d2 = 0.0f;
            for (uint32_t j = 0; j < dim; ++j) {
                const float diff = v[j] - query[j];
                d2 += diff * diff;
            }
            sc = -d2;
        } else {
            sc = simd::dot_fp32(v, query.data(), dim);
        }
        scores.push_back({sc, i});
    }
    std::partial_sort(scores.begin(), scores.begin() + k, scores.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<uint64_t> out;
    out.reserve(k);
    for (uint32_t i = 0; i < k; ++i) out.push_back(scores[i].second);
    return out;
}

double compute_recall(const std::vector<SearchResult>& got, const std::vector<uint64_t>& truth) {
    std::unordered_set<uint64_t> tset(truth.begin(), truth.end());
    size_t hits = 0;
    for (const auto& r : got) {
        if (tset.count(r.global_id)) ++hits;
    }
    return static_cast<double>(hits) / static_cast<double>(truth.size());
}

void gate1_crypto_simd_persistence() {
    std::cout << "[Gate 1] Crypto, SIMD (" << simd::active_simd_isa()
              << "), NaN Guard & .nsprint Persistence...\n";

    // SHA-256 NIST vector ("abc")
    const uint8_t abc[3] = {'a', 'b', 'c'};
    const auto h = crypto::Sha256::hash(abc);
    assert(h[0] == 0xba && h[1] == 0x78 && h[2] == 0x16 && h[3] == 0xbf);

    // SIMD XOR round-trip
    simd::AlignedBytes a(256), b(256), c(256);
    for (size_t i = 0; i < 256; ++i) {
        a[i] = static_cast<uint8_t>(i * 7 + 3);
        b[i] = static_cast<uint8_t>(i * 13 + 11);
        c[i] = a[i];
    }
    simd::xor_inplace(c.data(), b.data(), 256);
    simd::xor_inplace(c.data(), b.data(), 256);
    assert(crypto::ct_equal(a, c));

    // NaN input rejection
    index::IndexConfig cfg{};
    cfg.dim = 16;
    cfg.top_level_nodes = 4;
    cfg.branching_factor = 2;
    std::vector<float> bad_vecs(16 * 16, 1.0f);
    bad_vecs[7] = std::numeric_limits<float>::quiet_NaN();
    bool threw = false;
    try {
        (void)index::SprintIndexBuilder::build(bad_vecs, 16, cfg);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw && "NaN vector must be rejected");

    // Persistence round-trip (.nsprint)
    auto db = make_clustered_dataset(512, 32, 16, 42);
    index::IndexConfig pcfg{};
    pcfg.dim = 32;
    pcfg.top_level_nodes = 16;
    pcfg.branching_factor = 4;
    pcfg.quant_mode = index::QuantMode::SQ8;
    auto tree = index::SprintIndexBuilder::build(db, 512, pcfg);
    tree.save_to_file("/tmp/nibblx_sprint_gate1.nsprint");
    auto loaded = index::SprintTreeIndex::load_from_file("/tmp/nibblx_sprint_gate1.nsprint");
    assert(loaded.num_vectors == tree.num_vectors);
    assert(loaded.pir_levels.size() == tree.pir_levels.size());
    assert(loaded.level0_entries == tree.level0_entries);
    std::cout << "  PASS\n";
}

void gate2_obliviousness_zero_leakage() {
    std::cout << "[Gate 2] Obliviousness / Zero-Leakage Byte-Identical Traffic Audit...\n";
    const uint32_t N = 2000;
    const uint32_t D = 64;
    auto db = make_clustered_dataset(N, D, 40, 101);

    index::IndexConfig cfg{};
    cfg.dim = D;
    cfg.top_level_nodes = 32;
    cfg.branching_factor = 4;
    auto tree = index::SprintIndexBuilder::build(db, N, cfg);

    crypto::Key256 mac_key{};
    crypto::fill_os_random(mac_key);

    SprintServer server;
    server.init(tree, /*beam_width=*/6, mac_key);
    SprintClient client;
    client.preprocess(server, mac_key, /*rng_seed=*/999);

    // Query q0 (vector 0)
    server.reset_stats();
    SearchTimings t0{};
    auto r0 = client.search(server, std::span<const float>(db.data(), D), 10, &t0);
    const auto s0 = server.total_stats();
    assert(!r0.empty());

    // Completely distinct query q1 (vector 1337)
    server.reset_stats();
    SearchTimings t1{};
    auto r1 = client.search(server, std::span<const float>(db.data() + 1337ULL * D, D), 10, &t1);
    const auto s1 = server.total_stats();
    assert(!r1.empty());

    // Exact repeat query q0 (hits promoted cache -> must still send identical dummy traffic!)
    server.reset_stats();
    SearchTimings t_rep{};
    auto r_rep = client.search(server, std::span<const float>(db.data(), D), 10, &t_rep);
    const auto s_rep = server.total_stats();
    assert(r_rep.size() == r0.size());
    assert(r_rep[0].global_id == r0[0].global_id);

    // Multi-query batch (m = 8 queries) -> server must STILL see identical traffic!
    std::vector<std::span<const float>> batch8;
    for (uint32_t j = 0; j < 8; ++j) {
        batch8.emplace_back(db.data() + static_cast<size_t>(j * 111) * D, D);
    }
    server.reset_stats();
    SearchTimings tb{};
    auto rb = client.search_batch(server, batch8, 10, &tb);
    const auto sb = server.total_stats();
    assert(rb.size() == 8);

    // Assert byte-for-byte identical server view across q0, q1, repeat(q0), and batch(m=8)
    assert(s0.queries_answered == s1.queries_answered && s1.queries_answered == s_rep.queries_answered && s_rep.queries_answered == sb.queries_answered);
    assert(s0.records_xored == s1.records_xored && s1.records_xored == s_rep.records_xored && s_rep.records_xored == sb.records_xored);
    assert(s0.bytes_received == s1.bytes_received && s1.bytes_received == s_rep.bytes_received && s_rep.bytes_received == sb.bytes_received);
    assert(s0.bytes_sent == s1.bytes_sent && s1.bytes_sent == s_rep.bytes_sent && s_rep.bytes_sent == sb.bytes_sent);
    assert(t0.upload_bytes == t1.upload_bytes && t1.upload_bytes == tb.upload_bytes);
    assert(t0.download_bytes == t1.download_bytes && t1.download_bytes == tb.download_bytes);

    std::cout << "  PASS (q0 == q1 == repeat(q0) == batch(m=8): "
              << s0.queries_answered << " PIR ops, "
              << t0.upload_bytes << " B up, " << t0.download_bytes << " B down)\n";
}

void gate3_balance_and_dedup() {
    std::cout << "[Gate 3] Perfect Balance & Zero-Duplicate Top-K Invariant...\n";
    const uint32_t N = 3500;
    const uint32_t D = 64;
    auto db = make_clustered_dataset(N, D, 50, 202);

    index::IndexConfig cfg{};
    cfg.dim = D;
    cfg.top_level_nodes = 40;
    cfg.branching_factor = 4;
    auto tree = index::SprintIndexBuilder::build(db, N, cfg);

    // Check every PIR level satisfies exact balance & 64B alignment
    uint32_t prev_nodes = tree.level0_count;
    for (const auto& lv : tree.pir_levels) {
        assert(lv.num_blocks == prev_nodes);
        assert(lv.record_bytes % 64 == 0);
        assert(lv.packed_data.size() == static_cast<size_t>(lv.num_blocks) * lv.record_bytes);
        prev_nodes = lv.num_blocks * lv.branching_factor;
    }

    crypto::Key256 mac_key{};
    crypto::fill_os_random(mac_key);
    SprintServer server;
    server.init(tree, /*beam_width=*/8, mac_key);
    SprintClient client;
    client.preprocess(server, mac_key, 303);

    for (uint32_t q = 0; q < 20; ++q) {
        auto res = client.search(server, std::span<const float>(db.data() + static_cast<size_t>(q * 100) * D, D), 10);
        assert(res.size() == 10);
        std::unordered_set<uint64_t> seen;
        for (const auto& item : res) {
            assert(seen.insert(item.global_id).second && "Duplicate global_id in top-k!");
        }
    }
    std::cout << "  PASS (duplication overhead = " << (tree.duplication_ratio() * 100.0) << "%)\n";
}

void gate4_recall_accuracy() {
    std::cout << "[Gate 4] 10-Recall@10 >= 0.90 Gate (FP32 IP, SQ8 IP, FP32 L2)...\n";
    const uint32_t N = 4096;
    const uint32_t D = 64;
    auto db = make_clustered_dataset(N, D, 64, 777);

    // Create 30 perturbed test queries
    std::mt19937_64 qrng(888);
    std::normal_distribution<float> qnoise(0.0f, 0.05f);
    std::vector<std::vector<float>> queries(30, std::vector<float>(D));
    for (uint32_t q = 0; q < 30; ++q) {
        const float* base = db.data() + static_cast<size_t>((q * 131) % N) * D;
        for (uint32_t j = 0; j < D; ++j) queries[q][j] = base[j] + qnoise(qrng);
    }

    auto run_mode = [&](const char* label, index::Metric metric, index::QuantMode qm) {
        index::IndexConfig cfg{};
        cfg.dim = D;
        cfg.top_level_nodes = 48;
        cfg.branching_factor = 4;
        cfg.metric = metric;
        cfg.quant_mode = qm;
        auto tree = index::SprintIndexBuilder::build(db, N, cfg);

        crypto::Key256 mac_key{};
        crypto::fill_os_random(mac_key);
        SprintServer server;
        server.init(tree, /*beam_width=*/12, mac_key);
        SprintClient client;
        client.preprocess(server, mac_key, 444);

        double sum_recall = 0.0;
        for (uint32_t q = 0; q < 30; ++q) {
            auto got = client.search(server, queries[q], 10);
            auto truth = brute_force_topk(db, N, D, queries[q], metric, 10);
            sum_recall += compute_recall(got, truth);
        }
        const double avg_recall = sum_recall / 30.0;
        std::cout << "  " << label << ": 10-Recall@10 = " << avg_recall << "\n";
        assert(avg_recall >= 0.90 && "Recall@10 below 0.90 threshold!");
    };

    run_mode("FP32 InnerProduct", index::Metric::InnerProduct, index::QuantMode::FP32);
    run_mode("SQ8  InnerProduct", index::Metric::InnerProduct, index::QuantMode::SQ8);
    run_mode("FP32 Euclidean L2", index::Metric::L2, index::QuantMode::FP32);
    std::cout << "  PASS\n";
}

void gate5_mac_tamper_and_delta_patch() {
    std::cout << "[Gate 5] MAC 1-Bit Tamper Rejection & Live Delta-XOR Patching...\n";
    const uint32_t N = 1024;
    const uint32_t D = 32;
    auto db = make_clustered_dataset(N, D, 20, 505);

    index::IndexConfig cfg{};
    cfg.dim = D;
    cfg.top_level_nodes = 16;
    cfg.branching_factor = 4;
    auto tree = index::SprintIndexBuilder::build(db, N, cfg);

    crypto::Key256 mac_key{};
    crypto::fill_os_random(mac_key);
    SprintServer server;
    server.init(tree, /*beam_width=*/4, mac_key);
    SprintClient client;
    client.preprocess(server, mac_key, 606);

    // 1. Live Delta-XOR patch on level 0, block 0: overwrite first child with global_id = 999999
    const size_t payload_bytes = server.level_server(0).meta().record_bytes - 16;
    std::vector<uint8_t> new_payload(payload_bytes, 0);
    std::vector<float> hot_vec(D, 1.0f);
    index::encode_vector_entry(999999ULL, hot_vec.data(), server.layout(), new_payload.data());

    auto deltas = server.apply_delta_patch(0, 0, new_payload);
    client.apply_delta_patch(0, deltas);

    // Verify patched block passes MAC verification cleanly
    auto res_after_patch = client.search(server, hot_vec, 10);
    assert(!res_after_patch.empty());

    // 2. Flip 1 bit in EVERY block of level 0 -> guaranteed tamper detection on next fresh query
    SprintClient client2;
    client2.preprocess(server, mac_key, 607);
    for (uint32_t blk = 0; blk < server.level_server(0).meta().num_blocks; ++blk) {
        server.debug_flip_bit(0, blk, (blk * 7 + 3) % 64);
    }

    bool tamper_caught = false;
    try {
        (void)client2.search(server, std::span<const float>(db.data(), D), 10);
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("MAC verification failed") != std::string::npos) {
            tamper_caught = true;
        }
    }
    assert(tamper_caught && "1-bit server tampering MUST be rejected by MAC!");
    std::cout << "  PASS (Delta-XOR patch verified + 1-bit tamper rejected)\n";
}

void gate6_norm_hijack_batch_safety() {
    std::cout << "[Gate 6] Algorithm 4 Batch Norm-Hijacking Protection...\n";
    const uint32_t N = 2048;
    const uint32_t D = 64;
    auto db = make_clustered_dataset(N, D, 32, 909);

    index::IndexConfig cfg{};
    cfg.dim = D;
    cfg.top_level_nodes = 32;
    cfg.branching_factor = 4;
    auto tree = index::SprintIndexBuilder::build(db, N, cfg);

    crypto::Key256 mac_key{};
    crypto::fill_os_random(mac_key);
    SprintServer server;
    server.init(tree, /*beam_width=*/16, mac_key);
    SprintClient client;
    client.preprocess(server, mac_key, 910);

    // Average over 10 batch pairs: q_huge (norm 100.0) vs q_tiny (norm 0.01 — 10,000x smaller!)
    double sum_huge = 0.0, sum_tiny = 0.0;
    for (uint32_t t = 0; t < 10; ++t) {
        std::vector<float> q_huge(D), q_tiny(D);
        const size_t idx_h = (t * 73) % N;
        const size_t idx_t = (1000 + t * 89) % N;
        for (uint32_t j = 0; j < D; ++j) {
            q_huge[j] = db[idx_h * D + j] * 100.0f;
            q_tiny[j] = db[idx_t * D + j] * 0.01f;
        }
        std::vector<std::span<const float>> batch{q_huge, q_tiny};
        auto res = client.search_batch(server, batch, 10);
        auto truth_huge = brute_force_topk(db, N, D, q_huge, index::Metric::InnerProduct, 10);
        auto truth_tiny = brute_force_topk(db, N, D, q_tiny, index::Metric::InnerProduct, 10);
        sum_huge += compute_recall(res[0], truth_huge);
        sum_tiny += compute_recall(res[1], truth_tiny);
    }
    const double avg_huge = sum_huge / 10.0;
    const double avg_tiny = sum_tiny / 10.0;
    std::cout << "  100x-norm avg 10-Recall@10 = " << avg_huge
              << " | 0.01x-norm avg 10-Recall@10 = " << avg_tiny << "\n";
    assert(avg_tiny >= 0.85 && "Low-norm query was hijacked in batch!");
    assert(std::abs(avg_huge - avg_tiny) <= 0.15 && "Asymmetric beam allocation detected!");
    std::cout << "  PASS\n";
}

}  // namespace

int main() {
    std::cout << "=== NIBBLX-SPRINT v1.0.0 Verification Suite ===\n";
    gate1_crypto_simd_persistence();
    gate2_obliviousness_zero_leakage();
    gate3_balance_and_dedup();
    gate4_recall_accuracy();
    gate5_mac_tamper_and_delta_patch();
    gate6_norm_hijack_batch_safety();
    std::cout << "=== ALL 6/6 VERIFICATION GATES PASSED ===\n";
    return 0;
}
