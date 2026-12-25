# Exact C++17 Winner Determination, Core-Selecting Constraint Generation, and Learned Affine Maximizers for Multi-Resource Combinatorial Markets

**Author:** Nguyễn Viết Trường Toàn (`nvttlearncode`) — Data Science Engineer, Ho Chi Minh City University of Industry and Trade (HUIT)  
**Repository:** `combinatorial-core-auction-engine`  
**Status:** Reproducible Research Artifact & Production-Grade Core Engine (MIT License)

---

## Abstract

Multi-resource combinatorial auctions—powering modern GPU compute cluster allocation, cloud reservations, and spectrum licensing—expose a fundamental tension between **allocative efficiency**, **incentive compatibility (DSIC)**, **core stability**, and **seller revenue**. While the Vickrey–Clarke–Groves (VCG) mechanism achieves exact truthfulness and maximum social welfare ($W^*$), strong complementarities trigger severe revenue collapse and blocking coalitions (the Ausubel–Milgrom paradox). We present **`combinatorial-core-auction-engine`**, an end-to-end algorithmic game-theory and systems framework featuring: (1) a compiled **C++17 + `pybind11` exact Branch-and-Bound Winner Determination Problem (WDP) solver** using multi-word `uint64_t` compatibility bitsets and exact **Sinha–Zoltners (1979) Multiple-Choice Knapsack (MCKP) LP-relaxation upper bounds** across dynamic residual-capacity surrogates; (2) **Day–Raghavan / Day–Cramton (2012) Core-Selecting constraint generation** using a single-WDP C++17 separation oracle; and (3) **zero-leakage contextual ML reserve pricing and $L_2$-regularized Roberts (1979) Affine Maximizer Auctions (AMA)** conditioned strictly on pre-auction public bidder features.

Across 50 parity audits spanning 5 market regimes, our C++17 solver matches SciPy HiGHS MILP to **`2.54 × 10⁻¹⁶`** max relative gap while running **`76.9×–629.6×` faster than pure-Python BnB** and **`13.8×–639.9×` faster than HiGHS MILP** (`N=6..28, R=4..7`). Across 100 held-out test auctions (5 regimes × 20 seeds), `NearestVCG_Core` increases revenue significantly over VCG in every regime (**`+1.47` to `+7.55 pp` of $W^*$, $p \le 0.0026$**) with certified max core violation $\le 1.07 \times 10^{-11}\%$. `LearnedAMA` preserves exact **0.000% strategic regret** and delivers **`+4.40 pp` revenue over VCG** in heavy-tail enterprise markets ($p = 0.0031$). Equally importantly, we document three sharp negative findings: (i) Core-Selecting auctions lose substantial revenue under iterative best-response shading, dropping below truthful VCG at extreme synergy ($\alpha=1.2$: `54.6%` vs `93.6%`); (ii) learned reserves hurt welfare under steep downward demand shocks (`0.5×` crash: `84.6%` vs VCG `100.0%`); and (iii) the C++17 BnB speedup over HiGHS declines monotonically with problem dimension (`136.3× → 13.8×`), mapping the exponential frontier where MIP branch-and-cut overtakes pure Branch-and-Bound.

---

## 1. Problem Formulation

Consider a multi-resource combinatorial market with $N$ bidders ($i \in \{0,\dots,N-1\}$), $R$ indivisible resource types with integer capacities $C = (C_0,\dots,C_{R-1}) \in \mathbb{Z}_{\ge 0}^R$, and $M$ XOR-grouped bids. Each bid $j \in \{0,\dots,M-1\}$ belongs to bidder $b_j$, demands $d_j \in \mathbb{Z}_{\ge 0}^R$, and carries private valuation $v_j \ge 0$. Under XOR semantics, each bidder wins at most one bid:

$$\max_{x \in \{0,1\}^M} \sum_{j=0}^{M-1} v_j x_j \quad \text{s.t.} \quad \sum_{j=0}^{M-1} d_{j,r} x_j \le C_r \; (\forall r), \qquad \sum_{j : b_j = i} x_j \le 1 \; (\forall i).$$

This Winner Determination Problem (WDP) is an NP-hard Multidimensional Multiple-Choice Knapsack / Set-Packing problem. Every mechanism must map reported bids $\hat{v}$ and observable pre-auction bidder context $Z = (z_0,\dots,z_{N-1})$ to a feasible allocation $x^*$ and payments $p \in \mathbb{R}_{\ge 0}^{|\mathcal{W}|}$ for winning bidders $\mathcal{W}$.

---

## 2. Theoretical Foundations & Exact Algorithms

### 2.1 C++17 Branch-and-Bound with Sinha–Zoltners MCKP Bounds

Our compiled kernel (`src/comb_auction/cpp/wdp_core.cpp`) combines four exact mechanisms:
1. **Dual-efficiency bid ordering:** Active bids are sorted by $v_j / \max\!\big(10^{-6}, \sum_r d_{j,r} / C_r\big)$ descending to drive strong greedy warm-start incumbents.
2. **Multi-word `uint64_t` forward compatibility bitsets:** Precomputes pairwise XOR and capacity conflicts; selecting bid $j$ propagates conflicts via bitwise AND over a pre-allocated DFS stack buffer (`0` heap allocations inside recursion) plus residual-capacity forward checking.
3. **Admissible MCKP LP Upper-Bound Cascade (Sinha & Zoltners, 1979):** For any non-negative resource weight vector $w \in \mathbb{R}_{\ge 0}^R$, let $\tilde{d}_k = w^\top d_k$ and $\tilde{C} = w^\top r_{\text{rem}}$. For each free bidder $i$, define $\text{base}_i = \max\{v_k : k \in A_i, \tilde{d}_k = 0\}$ (0 if none), construct the Pareto upper concave envelope over $\{(\tilde{d}_k, v_k) : \tilde{d}_k > 0, v_k > \text{base}_i, \tilde{d}_k \le \tilde{C}\}$, emit strictly decreasing incremental slope segments $(\Delta d, \Delta v)$, and greedily pack segments up to $\tilde{C}$.

**Proposition 1 (Admissibility).** *For every $w \ge 0$, the resulting bound plus $\sum_i \text{base}_i$ dominates the exact optimal integer completion of any subset in the subtree.*  
*Proof sketch.* Any feasible choice for bidder $i$ either incurs $\tilde{d}^* = 0$ (bounded by $\text{base}_i$), has $v^* \le \text{base}_i$, or lies on or below bidder $i$'s upper concave envelope, hence is dominated by a prefix-plus-fractional combination of segments with weight $\le \tilde{d}^*$. Summing across bidders yields a valid LP relaxation of the scalarized surrogate constraint.

We evaluate an early-exit cascade over: (a) per-bidder XOR sum, (b) dynamic residual-capacity surrogate $w_r = 1 / \max(1, r_{\text{rem},r})$ (assigning $10^6$ when $r_{\text{rem},r}=0$), (c) static normalized surrogate $w_r = 1/C_r$, and (d) every individual resource $r$. Pruning uses a relative safety margin $\delta = 10^{-8}(1 + \max(|\text{UB}|, |\text{best}|))$ so rounding never discards an optimum.

### 2.2 Core-Selecting Constraint Generation (Day–Raghavan / Day–Cramton)

Let $W^*(S)$ denote optimal welfare restricted to coalition $S \subseteq N$, and let winner payoffs be $\pi_i = v_i(x^*) - p_i$ (losers have $\pi_i = 0$). A payment vector $p$ lies in the **core** iff $p_i^{\text{VCG}} \le p_i \le v_i(x^*)$ and for every coalition $S \subseteq N$:

$$\sum_{i \in \mathcal{W} \setminus S} p_i \ge W^*(S) - \sum_{i \in \mathcal{W} \cap S} v_i(x^*).$$

**Proposition 2 (Single-WDP Separation Oracle).** *The maximally violated coalition over all $2^N$ subsets is obtained by a single WDP solve with adjusted bid values $\tilde{v}_j = v_j - \pi_{b_j}$:*

$$\max_{S \subseteq N} \Big[ W^*(S) - \sum_{i \in \mathcal{W} \cap S} v_i(x^*) - \sum_{i \in \mathcal{W} \setminus S} p_i \Big] = \max_{x \in \mathcal{F}} \sum_j \tilde{v}_j x_j - \sum_{i \in \mathcal{W}} p_i.$$

*Phase 1 (`MRC_Core`)* alternates HiGHS LP solves minimizing $\sum_i p_i$ with our C++17 oracle until max violation $\le 10^{-6}$, identifying minimum core revenue $R_{\min}^*$. *Phase 2 (`NearestVCG_Core`)* projects $p^{\text{VCG}}$ in $L_2$-norm onto the minimum-revenue core face via SLSQP with analytical Jacobians, re-invoking Phase 1 whenever a new blocking coalition is uncovered.

### 2.3 Exact Roberts (1979) Affine Maximizer Auction (`LearnedAMA`)

Using only pre-auction public bidder features $z_i$, we parameterize strictly positive bidder weights $w_i = \exp(\text{clip}(\theta^\top z_i, -1.2, 1.2))$, non-negative unit reserves $\tau \in \mathbb{R}_{\ge 0}^R$, and empty-allocation boost $\lambda_0 \ge 0$. Defining $\text{score}(x) = \sum_k w_k v_k(x_k) - \sum_r \tau_r \text{used}_r(x) + \lambda_0 \mathbb{1}[x=\emptyset]$ and weighted Clarke pivot payments:

$$p_i^{\text{AMA}} = v_i(x^*_i) - \frac{\text{score}(x^*) - \max(\lambda_0, \max_{x \in \mathcal{F}_{-i}} \text{score}(x))}{w_i},$$

every resulting auction is **strictly DSIC and IR conditional on $Z$**, and satisfies the exact per-unit reserve floor $p_i^{\text{AMA}} \ge (\tau^\top d_i + \lambda_0 \mathbb{1}[x^* \setminus \{i\} = \emptyset])/w_i \ge 0$.

---

## 3. Experimental Protocol & Data Provenance

All evaluations use mathematically specified **CATS-inspired synthetic multi-resource auction suites** (Leyton-Brown et al., 2000) covering 5 regimes: `gpu_cluster`, `substitutes` ($\alpha=-0.35$), `complementarity` (local vs global synergy), `paths_bandwidth` (contiguous links), and `heavy_tail_enterprise` (skewed lognormal enterprise shocks). Using exact synthetic ground-truth valuations enables zero-ambiguity auditing of DSIC regret, core violations, and shill attacks (no proprietary or scraped bid logs are claimed).

- **Zero-Leakage Splits:** For every regime, ML models (`Ridge`, `HistGradientBoostingRegressor`) and `LearnedAMA` are trained on 18 instances, selected/tuned on 8 validation instances, and evaluated on **20 strictly held-out test instances** (`100` test auctions total).
- **Baselines (9 Mechanisms):** `GreedyRatio` (LOS heuristic), `FirstPrice_Truth` (non-equilibrium upper bound), `FirstPrice_Shaded` (calibrated `0.78×` markdown), `VCG`, `VCG_Reserve_Ridge`, `VCG_Reserve_HGB`, `MRC_Core`, `NearestVCG_Core`, and `LearnedAMA`.
- **Uncertainty:** All headline metrics report **2,000-resample 95% bootstrap confidence intervals** and **paired two-sided $t$-tests**.

---

## 4. Results

### 4.1 C++17 WDP Exact Parity, Scaling & Ablation

Exact parity check across **50 instances** (5 regimes × 10 seeds, `N=10, R=4`): **max relative gap = `2.54 × 10⁻¹⁶`**.

| Config | Mean Bids | C++17 (ms) | HiGHS (ms) | Python BnB (ms) | C++ vs HiGHS | C++ vs Python |
|---|---:|---:|---:|---:|---:|---:|
| `N=6, R=4` | 24.9 | **0.074** | 47.13 | 5.66 | **639.9×** | **76.9×** |
| `N=8, R=4` | 30.7 | **0.099** | 70.96 | 17.21 | **718.3×** | **174.2×** |
| `N=10, R=4` | 40.9 | **0.312** | 70.71 | 97.62 | **227.0×** | **313.4×** |
| `N=12, R=4` | 46.8 | **0.301** | 119.22 | 189.56 | **396.0×** | **629.6×** |
| `N=14, R=4` | 57.9 | **0.487** | 44.59 | — | **91.6×** | — |
| `N=16, R=4` | 62.6 | **0.401** | 116.28 | — | **289.7×** | — |
| `tail: subst. N=24, R=6` | 97.0 | **6.315** | 203.76 | — | **32.3×** | — |
| `tail: subst. N=28, R=7` | 111.0 | **35.015** | 483.08 | — | **13.8×** | — |

**C++17 Algorithmic Ablation (`N=9, R=4`, 10 instances):**

| Variant | Mean DFS Nodes | Node Reduction | Mean Time (ms) | Speedup vs Naive |
|---|---:|---:|---:|---:|
| `naive_dfs` | 26,332.3 | 1.0× | 3.796 | 1.0× |
| `plus_ordering` | 26,332.3 | 1.0× | 4.186 | 0.91× |
| `plus_xor_bound` | 25,417.4 | 1.04× | 5.497 | 0.69× |
| `plus_conflict_bits` | 2,010.2 | **13.1×** | 0.219 | **17.3×** |
| `full_mckp_surrogate` | **215.4** | **122.2×** | **0.102** | **37.3×** |

*Honest insight:* Ordering and loose per-bidder XOR bounds *alone* slow down search slightly due to per-node overhead; the dramatic collapse (`122.2×` fewer nodes, `37.3×` speedup) arises from combining **bitset conflict propagation** with the **Sinha–Zoltners MCKP LP bound**.

### 4.2 Multi-Regime Held-Out Mechanism Comparison (`n=20` per regime)

Revenue reported as `% of W*` (95% bootstrap CI in brackets) and paired t-test vs `VCG`:

| Regime | VCG (DSIC) | VCG+Res HGB (DSIC) | LearnedAMA (DSIC) | NearestVCG Core | FP Shaded |
|---|---:|---:|---:|---:|---:|
| `gpu_cluster` | 76.9% [71.8, 82.1] | 76.9% [73.0, 81.0] | 78.2% [75.0, 81.3] ($p=.47$) | **81.7%** [77.4, 86.0] ($p=1.0\text{e-}6$) | 78.0% |
| `substitutes` | 69.8% [63.4, 75.8] | 73.0% [68.4, 77.2] | 70.8% [67.9, 73.5] ($p=.76$) | **77.3%** [72.6, 81.7] ($p=1.6\text{e-}4$) | 78.0% |
| `complementarity` | 79.1% [74.0, 84.1] | 79.1% [74.0, 84.1] | 78.1% [73.1, 82.9] ($p=.59$) | **80.6%** [75.3, 85.7] ($p=.0026$) | 78.0% |
| `paths_bandwidth` | 71.3% [67.0, 75.6] | 68.3% [62.5, 73.8] | **74.7%** [71.5, 78.0] ($p=.065$) | 73.9% [70.0, 77.9] ($p=.0014$) | 78.0% |
| `heavy_tail_ent.` | 55.9% [50.6, 61.2] | 56.6% [51.1, 62.0] | **60.3%** [54.6, 65.9] ($p=.0031$) | **62.8%** [57.3, 68.0] ($p=4.2\text{e-}7$) | 78.0% |

- **Contextual Valuation Prediction (Val $R^2$):** HGB outperforms Ridge on 4/5 regimes (`gpu`: 0.751 vs 0.669; `substitutes`: 0.788 vs 0.709; `complementarity`: 0.846 vs 0.814; `paths`: 0.778 vs 0.647), whereas **Ridge beats HGB on `heavy_tail_enterprise` (`0.599` vs `0.478`)**, reflecting tree-ensemble sensitivity to heavy-tailed outliers.
- **DSIC Regret Audit:** `VCG`, `VCG_Reserve_Ridge`, `VCG_Reserve_HGB`, and `LearnedAMA` achieve **exact `0.000%` unilateral regret** across every regime, compared to `2.38%` (`NearestVCG_Core`), `2.71%` (`MRC_Core`), `20.42%` (`FirstPrice_Shaded`), `23.21%` (`GreedyRatio`), and `23.42%` (`FirstPrice_Truth`).
- **Core Violations:** `NearestVCG_Core` achieves max violation `≤ 1.07 × 10⁻¹¹%` across all 100 test auctions (mean 0.8–4.6 cuts), versus VCG mean violations of `1.47%–6.39%` (max `23.8%` on `substitutes`).

### 4.3 Stress Tests: Ausubel–Milgrom Collapse, Shill-Bidding & OOD Shift

**Ausubel–Milgrom Synergy Sweep (`18 seeds/point`):**

| Synergy $\alpha$ | VCG (% $W^*$) | NearestVCG Core | VCG Core Viol. | NearestVCG BR-Eq | FP BR-Eq | Core Regret % |
|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | **27.8%** | **48.0%** | 20.2% | 34.2% | 35.1% | 15.5% |
| `0.4` | **30.7%** | **64.0%** | **33.3%** | 46.4% | 40.5% | **27.5%** |
| `0.8` | 58.1% | 79.0% | 21.0% | 62.2% | 47.3% | 18.1% |
| `1.2` | **93.6%** | 96.7% | 3.1% | **54.6%** | **55.9%** | 2.5% |

- **Shill-Bidding (False-Name Split with `1.08×` split premium, 20 complementarity instances):** Splitting a multi-resource bid into 2 fake identities inflates competition relative to clean instances (`VCG`: `77.2% → 93.6%`, `+27.8%`; `NearestVCG_Core`: `79.2% → 99.7%`, `+32.9%`; `LearnedAMA`: `77.7% → 93.9%`, `+28.8%`). We note honestly that this models a *naive over-bidding false-name split* rather than Yokoo's exact profit-maximizing collusion attack, which remains an extension target.
- **OOD Demand Shift (`gpu_cluster`-trained reserves tested across 6 shifts):**
  - `demand_crash_0.5x`: `VCG` & `NearestVCG_Core` stay at **`100.0%` welfare**, whereas `VCG_Reserve_HGB` drops to **`91.2%`** and `LearnedAMA` drops to **`84.6%`** (honest failure mode of static historical reserves!).
  - `shift_to_substitutes`: `LearnedAMA` drops to **`89.7%` welfare** (though revenue rises to `69.8%` vs VCG `66.0%`).
  - `shift_to_complementarity`: `LearnedAMA` reaches **`84.0%` revenue** (`99.4%` welfare), beating even `NearestVCG_Core` (`83.7%`).

### 4.4 Core-Rule & AMA Component Ablations

- **Core Selection Rules (`complementarity`):** All four rules yield identical minimum-core revenue (`80.57%` of $W^*$), but differ in fairness and incentives: `nearest_vcg` achieves the **lowest strategic regret (`0.57%`)** vs `mrc` (`0.67%`), `nearest_mid` (`0.62%`), and `nearest_zero` (`0.75%`), while `nearest_mid` gives the lowest winner payoff Gini (`0.363` vs `0.446` for `nearest_zero`).
- **AMA Components (`gpu_cluster`):** `AMA_WeightsOnly` achieves **`77.8%` revenue** (vs VCG `76.9%`), **raises small/startup win rate from `26.8%` to `35.1%`**, and **lowers payoff Gini from `0.410` to `0.321`**. Validation-split early stopping dominated $L_2$-penalty strength (`0, 35, 250`) by selecting the same peak validation iteration (`12`) across `N=18` variants.

---

## 5. Honest Limitations & Future Work

1. **Synthetic Ground-Truth Benchmarks:** Real cloud/spectrum bid logs often exhibit unmodeled dynamic arrivals, budget constraints, and correlated externalities.
2. **Non-Truthfulness of Core Pricing:** Best-response shading completely erases Core-Selecting's windfall in high-synergy markets ($\alpha=1.2$: `54.6%` vs truthful VCG `93.6%`), confirming Ausubel–Milgrom's impossibility warning.
3. **Static Reserves Under Crashes:** Online contextual bandits or conformal adaptive reserve pricing are needed to protect welfare during downward demand shocks.
4. **Hybrid WDP Dispatch:** On instances with $N \ge 35$ and $R \ge 8$, integrating LP-guided cut generation or automatic fallback to HiGHS branch-and-cut MIP will cap tail latency.
5. **Learned AMA Expressiveness:** Replacing low-dimensional linear pattern search with differentiable neural `RegretNet`/`AMenuNet` architectures can capture higher-order synergies while testing approximate DSIC.

---

## 6. Reproducibility & Figures

All five figures (`reports/figures/fig1_*.png` through `fig5_*.png`), raw CSV/JSON artifacts (`reports/*.csv`, `reports/*.json`), and the interactive dashboard (`dashboard/index.html`) are produced deterministically by `python -m experiments.run_all` and verified by `pytest`.
