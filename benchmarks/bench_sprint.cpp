// NIBBLX-SPRINT v1.0.0 — End-to-End Latency, Ser/Des & Memory Benchmark
// Brand: NIBBLX · 4 BITS (0xNB) — "Own Every Bit."

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "nibblx_sprint/sprint_engine.hpp"

using namespace nibblx::sprint;

namespace {

std::vector<float> gen_clustered(uint32_t n, uint32_t dim, uint32_t clusters, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> cd(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    std::vector<float> centers(static_cast<size_t>(clusters) * dim);
    for (uint32_t c = 0; c < clusters; ++c) {
        float* cp = centers.data() + static_cast<size_t>(c) * dim;
        for (uint32_t j = 0; j < dim; ++j) cp[j] = cd(rng);
        float norm = std::sqrt(simd::l2_norm_sq(cp, dim));
        if (norm > 1e-6f) for (uint32_t j = 0; j < dim; ++j) cp[j] /= norm;
    }
    std::vector<float> db(static_cast<size_t>(n) * dim);
    for (uint32_t i = 0; i < n; ++i) {
        const float* cp = centers.data() + static_cast<size_t>(i % clusters) * dim;
        float* vp = db.data() + static_cast<size_t>(i) * dim;
        for (uint32_t j = 0; j < dim; ++j) vp[j] = cp[j] + nd(rng);
        float norm = std::sqrt(simd::l2_norm_sq(vp, dim));
        if (norm > 1e-6f) for (uint32_t j = 0; j < dim; ++j) vp[j] /= norm;
    }
    return db;
}

void run_bench(const char* name, uint32_t N, uint32_t D, index::QuantMode qm, uint32_t beam_w) {
    auto db = gen_clustered(N, D, 128, 2026);
    index::IndexConfig cfg{};
    cfg.dim = D;
    cfg.top_level_nodes = 100;
    cfg.branching_factor = 4;
    cfg.quant_mode = qm;
    cfg.kmeans_iters = 8;

    const auto tb0 = std::chrono::steady_clock::now();
    auto tree = index::SprintIndexBuilder::build(db, N, cfg);
    const double build_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tb0).count();

    size_t index_bytes = tree.level0_entries.size();
    for (const auto& lv : tree.pir_levels) index_bytes += lv.packed_data.size();

    crypto::Key256 mac_key{};
    crypto::fill_os_random(mac_key);

    SprintServer server;
    server.init(tree, beam_w, mac_key);
    SprintClient client;
    client.preprocess(server, mac_key, 12345);

    // Single-query average over 20 queries
    SearchTimings s_sum{};
    constexpr uint32_t kRuns = 20;
    for (uint32_t i = 0; i < kRuns; ++i) {
        SearchTimings t{};
        (void)client.search(server, std::span<const float>(db.data() + static_cast<size_t>((i * 97) % N) * D, D), 10, &t);
        s_sum.server_ms += t.server_ms;
        s_sum.client_ms += t.client_ms;
        s_sum.serdes_ms += t.serdes_ms;
        s_sum.upload_bytes = t.upload_bytes;
        s_sum.download_bytes = t.download_bytes;
        s_sum.rounds = t.rounds;
    }
    const double avg_srv = s_sum.server_ms / kRuns;
    const double avg_cli = s_sum.client_ms / kRuns;
    const double avg_ser = s_sum.serdes_ms / kRuns;
    const double avg_tot = avg_srv + avg_cli + avg_ser;

    // Batch m=10 amortized latency
    std::vector<std::span<const float>> batch10;
    for (uint32_t j = 0; j < 10; ++j) {
        batch10.emplace_back(db.data() + static_cast<size_t>((j * 251) % N) * D, D);
    }
    SearchTimings bt{};
    (void)client.search_batch(server, batch10, 10, &bt);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[" << name << "] N=" << N << " D=" << D << " w=" << beam_w
              << " rounds=" << s_sum.rounds
              << " index=" << (static_cast<double>(index_bytes) / (1024.0 * 1024.0)) << " MB"
              << " build=" << build_ms << " ms\n";
    std::cout << "  Single (m=1):  Server=" << avg_srv << " ms | Client=" << avg_cli
              << " ms | Ser/Des=" << avg_ser << " ms ("
              << std::setprecision(1) << (100.0 * avg_ser / avg_tot) << "%)"
              << std::setprecision(3) << " | Total=" << avg_tot << " ms"
              << " | Comm=" << ((s_sum.upload_bytes + s_sum.download_bytes) / 1024.0) << " KB\n";
    std::cout << "  Batch (m=10):  Amortized Server=" << (bt.server_ms / 10.0)
              << " ms/q | Amortized Total=" << ((bt.server_ms + bt.client_ms + bt.serdes_ms) / 10.0)
              << " ms/q\n";
}

}  // namespace

int main() {
    std::cout << "=== NIBBLX-SPRINT v1.0.0 Benchmark (ISA: " << simd::active_simd_isa() << ") ===\n";
    run_bench("FP32-16K-128D", 16384, 128, index::QuantMode::FP32, 8);
    run_bench("SQ8-16K-128D ", 16384, 128, index::QuantMode::SQ8, 8);
    run_bench("SQ8-60K-128D ", 60000, 128, index::QuantMode::SQ8, 8);
    return 0;
}
