# NIBBLX-SPRINT v1.0.0 — Mathematical & Cryptographic Specification

**Brand:** `NIBBLX · 4 BITS` (`0xNB`) — *"Own Every Bit."*  
**Research Anchor:** *SPRINT: Scalable Private Retrieval with Indexed Neighbor Trees* (Xu, Cormode, Ferhatosmanoglu, `arXiv:2612.04567`, Dec 2026)  
**Architecture:** 100% Standalone, Zero-Dependency Pure C++20 Engine

---

## 1. Threat Model & Query Privacy (Definition 4.1)

A single semi-honest server hosts a public vector database $V \in \mathbb{R}^{N \times d}$. Independent clients hold private query vectors $q \in \mathbb{R}^d$ (or query batches $Q = \{q_1, \dots, q_m\}$) and seek the top-$k$ nearest neighbors under Inner Product, Cosine, or Euclidean $L_2$ similarity.

**Security Goal:** For any two queries $q_0, q_1$ (and any batch sizes $m_0, m_1$ under fixed beam width $w$), the server's observable transcript $M_{A, q_0}$ and $M_{A, q_1}$ (including round count, packet byte lengths, bucket query counts, and memory access counts) are computationally indistinguishable.

---

## 2. Perfectly Balanced Hierarchical Tree (Algorithms 2 & 3, Theorem 4.3)

1. **Level-Uniform Fan-Out:** At every non-leaf level $l$, every parent node has exactly $b_l$ children ($b_l = b$ for internal levels, $b_h \in [1, 3b-1]$ for the leaf level when $|\mathcal{C}_0^{(l)}| < 3b$).
2. **Capacity-Constrained Partitioning:** For $n$ vectors and $K$ clusters, enforce $1 \le |C_k| \le S = \lceil n/K \rceil$. Underfull clusters ($|C_k| < S$) are supplemented with the top-$\delta$ ($\delta = S - |C_k|$) highest inner-product vectors from other clusters (never dummy-padded), bounding duplication to $\Delta \le K - 1$ per cluster call (empirically $6.5\%\text{–}12.3\%$).
3. **Optimal Branching Factor:** Minimizing $f(b) = \frac{\sqrt{b(b-1)}}{\sqrt{b}-1}$ yields $b^* = \frac{3+\sqrt{5}}{2} \approx 2.618$ (asymptotic integer $b=3$, practical sweet spot $b \in \{3, 4, 5\}$).
4. **Sibling Packing:** All $b_l$ children of parent $p$ are stored contiguously in a single 64-byte aligned packed record of size:
   $$R_l = \text{align\_up}(b_l \cdot \text{entry\_bytes} + 16,\; 64)$$
   reducing per-round PIR queries from $b_l \cdot w$ to exactly $w$.

---

## 3. Standalone Even-Split RMS24/Piano Single-Server PIR (`sprint_pir.hpp`)

Let a PIR table hold $M$ records partitioned into an **even** number of chunks $C = 2k \ge 2$, each of size $L = \lceil M / C \rceil$.

- **Offline Hints:** Each primary hint $h$ selects a uniform random subset $S_h \subset [0, C-1]$ of size $k + 1$ and computes:
  $$\text{parity}_h = \bigoplus_{c \in S_h} \text{DB}[c][r_{h, c}], \quad r_{h, c} = \text{PRF}_{k_h}(c) \bmod L$$
  Backup hints select uniform random subsets $T_b$ of size $k$.
- **Online Query for $(c^*, o^*)$:**
  1. If $(c^*, o^*)$ is in `promoted_cache`, read locally and issue an independent uniform dummy query (zero equality leakage).
  2. Otherwise, pick an unspent primary hint $h$ with $c^* \in S_h$ and $r_{h, c^*} = o^*$.
  3. Define $A = S_h \setminus \{c^*\}$ ($|A| = k$) and $B = [0, C-1] \setminus A$ ($|B| = k$, $c^* \in B$).
  4. Flip a fair bit $\text{flip} \in \{0, 1\}$: place $A$ in Group $\text{flip}$ and $B$ in Group $1 - \text{flip}$. Send real offsets $r_{h, c}$ for $c \in A$ and independent uniform random offsets for $c \in B$.
- **Exact Zero-Leakage Proof:** For every $k$-subset $X \subset [0, 2k-1]$:
  $$\Pr[\text{Group}_0 = X] = \frac{1}{2 \binom{2k-1}{k}} = \frac{1}{\binom{2k}{k}}$$
  independent of $c^*$, and all $C$ offsets are independent uniform over $[0, L-1]$.
- **Recovery & Integrity:** Client recovers $\text{DB}[c^*][o^*] = \text{parity}_h \oplus \text{ans}_{\text{flip}}$ and verifies the 128-bit domain-separated `HMAC-SHA-256-128` tag in constant time.

---

## 4. 3-Way Cuckoo PBC + Oblivious Fallback (`sprint_pbc.hpp`)

To retrieve $w$ packed blocks per level without chunk collisions or $O(w\sqrt{M_l})$ overhead:
- Hash each block $x \in [0, M_l - 1]$ into 3 distinct buckets out of $B_l = \max(3, \lceil 1.5w \rceil)$ independent PIR tables.
- Client runs Cuckoo placement so each bucket receives **at most 1 real query** (unused buckets receive valid dummy queries).
- A full-level **1-slot Oblivious Fallback PIR** is **always** queried every round (serving any evicted item, or a dummy query when Cuckoo succeeds).
- **Result:** $0\%$ placement failure, $0\%$ chunk collision leakage, and total server work $O(\sqrt{w \cdot M_l})$ per level, summing to $\tilde{O}(d\sqrt{bwN})$ independent of tree height $h$.

---

## 5. Metric Transforms, Quantization & Batch Safety

- **Euclidean $L_2 \to \text{MIPS}$:** Set $\alpha = \sqrt{\max_v \|v\|_2^2} \cdot (1 + 10^{-5})$, store $v' = [v;\; \sqrt{\max(0, \alpha^2 - \|v\|_2^2)}]$ (NaN-proof), and transform query $q' = [q;\; 0]$.
- **SQ8 Per-Vector Affine Quantization:** $v_j \approx s \cdot q_j + \mu$, $q_j \in [-127, 127]$, giving $\langle v, y \rangle = s \sum_j q_j y_j + \mu \sum_j y_j$ with **4x smaller RAM and PIR download**.
- **Algorithm 4 Norm-Hijack Guard:** For multi-query batch $Q = \{q_1, \dots, q_m\}$, shared beam queue $\mathcal{Q}'$ scores nodes via $\max_j \langle v, q_j / \|q_j\|_2 \rangle$ (keyed by unique tree node index), while per-query output queues $\mathcal{Q}_j$ score exact $\langle v, q_j \rangle$ and deduplicate by `global_vec_id`.
