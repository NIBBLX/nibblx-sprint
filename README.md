# NIBBLX-SPRINT v1.0.0

<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_nibblx_lockup_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_nibblx_lockup.png">
    <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_nibblx_lockup_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_nibblx_lockup.png">
    <img src="assets/logo_nibblx_lockup.png" alt="NIBBLX — Own Every Bit." height="52">
  </picture>
  </picture>
  &nbsp;&nbsp;
  <img src="assets/logo_0xnb.png" alt="0xNB" height="44">
</p>

**Standalone, Zero-Dependency Pure C++20 Private Vector Search & Private RAG Engine**  
`NIBBLX · 4 BITS (0xNB)` — *"Own Every Bit."*  
**Author:** Akash Patra (GitHub: `NIBBLX`, ORCID: `0009-0002-6774-7734`)

Implements **SPRINT: Scalable Private Retrieval with Indexed Neighbor Trees** ([arXiv:2612.04567](https://arxiv.org/abs/2612.04567), Dec 2026) as a 100% self-contained C++20 engine—zero external libraries, RAII-only memory management (zero raw owning `new`/`delete`/`malloc`/`free`), AVX-512F / AVX2+FMA / NEON SIMD kernels, Even-Split RMS24/Piano Single-Server PIR, 3-Way Cuckoo Probabilistic Batch Codes (PBC) with constant-traffic Oblivious Fallback, SQ8 quantization, constant-time HMAC-SHA-256-128 integrity verification, and live Delta-XOR patching.

---

## Verified Dual-Platform Benchmarks (`w = 8`, `10-Recall@10 >= 0.94`)

Compiled with `g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror` (0 warnings). Verified on both a server CPU (**Intel Xeon Platinum 8481C, `AVX-512F`**) and a consumer **8 GB RAM Windows/WSL laptop (`AVX2+FMA`)**.

### 1. Consumer 8 GB Laptop (Windows/WSL, `AVX2+FMA`)
| Configuration (`w=8`) | Rounds | Index Size | Build Time | Single (`m=1`) Server | Single Client | Ser/Des (%) | Single Total | Batch (`m=10`) Server | Batch Total | Comm / Query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32-16K-128D** | 3 | 8.283 MB | 334.85 ms | 0.249 ms | 0.424 ms | 0.112 ms (14.2%) | 0.784 ms | 0.029 ms/q | 0.105 ms/q | 229.13 KB |
| **SQ8-16K-128D** | 3 | 2.370 MB | 332.22 ms | 0.078 ms | 0.176 ms | 0.019 ms (7.1%) | 0.273 ms | 0.007 ms/q | 0.049 ms/q | 68.25 KB |
| **SQ8-60K-128D** | 4 | 9.499 MB | 1775.48 ms | **0.176 ms** | 0.283 ms | **0.030 ms (6.1%)** | **0.489 ms** | **0.020 ms/q** | **0.082 ms/q** | **85.88 KB** |

### 2. Server CPU (Intel Xeon Platinum 8481C, `AVX-512F`)
| Configuration (`w=8`) | Rounds | Index Size | Build Time | Single (`m=1`) Server | Single Client | Ser/Des (%) | Single Total | Batch (`m=10`) Server | Batch Total | Comm / Query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32-16K-128D** | 3 | 8.283 MB | 158.17 ms | 0.119 ms | 0.305 ms | 0.048 ms (10.1%) | 0.471 ms | 0.010 ms/q | 0.069 ms/q | 229.13 KB |
| **SQ8-16K-128D** | 3 | 2.370 MB | 159.19 ms | 0.027 ms | 0.128 ms | 0.012 ms (7.3%) | 0.167 ms | 0.002 ms/q | 0.026 ms/q | 68.25 KB |
| **SQ8-60K-128D** | 4 | 9.499 MB | 880.51 ms | **0.087 ms** | 0.194 ms | **0.023 ms (7.7%)** | **0.304 ms** | **0.008 ms/q** | **0.041 ms/q** | **85.88 KB** |

> **Comparison vs. Reference SPRINT Prototype (`arXiv:2612.04567`, Table 6 & 7):** The academic Go+Python reference repo ([github.com/xuefeng-xu/sprint](https://github.com/xuefeng-xu/sprint)) recommends `>= 128 GB` RAM and reports `0.64 ms` server time, `2.71 ms` total, and `60.9%–67.9%` Ser/Des overhead on real 512D FP32 Cifar60K vectors (Xeon W-2245, 512 GB RAM). `NIBBLX-SPRINT v1.0.0` evaluates synthetic clustered 128D vectors (FP32 & SQ8), fitting 60K SQ8 vectors in **9.50 MB** RAM with **6.1%–14.2%** Ser/Des overhead across both FP32 and SQ8 and sub-millisecond total latency even on an 8 GB consumer laptop.

---

## Seven Self-Contained Pure C++20 Modules
- `include/nibblx_sprint/sprint_crypto.hpp` — FIPS 180-4 SHA-256, domain-separated HMAC-SHA-256-128, OS-seeded ChaCha20 CSPRNG, AES-NI / SipHash PRF, constant-time compare.
- `include/nibblx_sprint/sprint_simd.hpp` — AVX-512F / AVX2+FMA / NEON / Scalar SIMD XOR, FP32 & SQ8 dot products, 64B-aligned RAII allocator.
- `include/nibblx_sprint/sprint_wire.hpp` — Zero-copy little-endian POD wire framing over `std::span<const uint8_t>`.
- `include/nibblx_sprint/sprint_pir.hpp` — Even-Split RMS24/Piano Single-Server PIR with exact $1/\binom{2k}{k}$ partition privacy, `promoted_cache` dummy routing, MAC verification, and Delta-XOR patching.
- `include/nibblx_sprint/sprint_pbc.hpp` — 3-Way Cuckoo PBC + constant-traffic 1-slot Oblivious Fallback PIR (absorbs single-item cuckoo overflows with constant traffic).
- `include/nibblx_sprint/sprint_index.hpp` — Capacity-Constrained $K$-Means++, SPRINT Algorithms 2 & 3 Balanced Tree Builder, Sibling Packing, NaN-safe L2-to-MIPS transform, FP32/SQ8 quantization, `.nsprint` persistence.
- `include/nibblx_sprint/sprint_engine.hpp` — `SprintServer` & `SprintClient` (Algorithms 1 & 4, Fair Round-Robin Norm-Hijack Guard, fixed-$w$ dummy padding).
- `docs/MATH_SPEC.md` — Complete mathematical & cryptographic specification.
- `docs/nibblx-sprint-v1.0.0-whitepaper.pdf` — Publication-grade branded technical whitepaper.

---

## 6-Gate Automated Verification (`verify_all.sh`)

```bash
chmod +x verify_all.sh
./verify_all.sh
```

Verifies both **Release (`-O3 -march=native`)** and **ASan + UBSan (`-fsanitize=address,undefined`)** with 0 warnings, 0 memory leaks, and 0 UB:
1. **Gate 1 (Crypto, SIMD, NaN Guard & `.nsprint` Persistence):** PASS
2. **Gate 2 (Obliviousness / Zero-Leakage Audit):** PASS (`q0 == q1 == repeat(q0) == batch(m=8)`: `30 PIR ops, 864 B up, 60,310 B down`)
3. **Gate 3 (Perfect Balance & Zero-Duplicate Top-K):** PASS (`15.43%` duplication overhead, 0 duplicates in top-10)
4. **Gate 4 (`10-Recall@10 >= 0.90`):** PASS (`FP32 IP = 0.953`, `SQ8 IP = 0.943`, `FP32 L2 = 0.953`)
5. **Gate 5 (MAC 1-Bit Tamper Rejection & Live Delta-XOR Patching):** PASS
6. **Gate 6 (Algorithm 4 Batch Norm-Hijacking Protection):** PASS (`100x-norm = 0.80` vs `0.01x-norm = 0.87`)
