# combinatorial-core-auction-engine

[![CI](https://github.com/nvttlearncode/combinatorial-core-auction-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nvttlearncode/combinatorial-core-auction-engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20pybind11-00599C?logo=cplusplus&logoColor=white)](src/comb_auction/cpp/wdp_core.cpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Exact **C++17 + pybind11** Branch-and-Bound Winner Determination Problem (WDP) solver, **Day–Cramton (2012) Core-Selecting** cutting-plane auction pricing, **zero-leakage learned Roberts (1979) Affine Maximizer Auctions (AMA)**, and an **algorithmic game-theory auditing suite** (exact DSIC regret, core blocking-coalition separation oracle, best-response shading erosion, shill-bidding attacks, and allocative fairness) for multi-resource **cloud GPU compute & spectrum markets**.

- **Author:** Nguyễn Viết Trường Toàn (`nvttlearncode`) — Data Science Engineer @ HUIT
- **Full Technical Report:** [`PAPER.md`](PAPER.md)
- **Interactive Audit Dashboard:** [`dashboard/index.html`](dashboard/index.html) (`39.8 KB`, Plotly CDN, 5-regime filter)

---

## Key Verified Empirical Highlights

All results below are generated directly from reproducible experiments (`python -m experiments.run_all`), with **zero fabricated metrics**:

| Dimension | Verified Result |
|---|---|
| **C++17 vs HiGHS MILP Exact Parity** | **50 / 50 instances** across 5 regimes, max relative gap **`2.54 × 10⁻¹⁶`** |
| **C++17 Speedup vs Pure-Python BnB** | **`76.9×`** (`N=6`) → **`174.2×`** (`N=8`) → **`313.4×`** (`N=10`) → **`629.6×`** (`N=12`) |
| **C++17 Speedup vs SciPy HiGHS MILP** | **`639.9×`** (`N=6`), **`396.0×`** (`N=12`), **`289.7×`** (`N=16`), **`13.8×`** (`N=28, R=7, 111 bids`) |
| **C++17 Pruning Ablation (`N=9, R=4`)** | `26,332` → **`215` nodes** (**`122.2×` fewer nodes**, **`37.3×` faster** than naive DFS) |
| **Core-Selecting Revenue Lift vs VCG** | Significant across **all 5 regimes** (`+1.47` to `+7.55 pp` of $W^*$, paired t-test $p \le 0.0026$) |
| **Core Stability (C++17 Oracle)** | `NearestVCG_Core` & `MRC_Core`: **max violation `≤ 1.07 × 10⁻¹¹%`** of $W^*$ (vs VCG up to `23.8%`) |
| **Exact Truthfulness (DSIC Audit)** | `VCG`, `VCG_Reserve_*`, and `LearnedAMA`: **`0.000%` unilateral deviation regret** |
| **DSIC Revenue Lift (`LearnedAMA`)** | **`+4.40 pp`** over VCG in `heavy_tail_enterprise` ($p = 0.0031$); **`+3.45 pp`** in `paths_bandwidth` ($p = 0.0649$) |
| **Ausubel–Milgrom Collapse ($\alpha = 0.4$)** | `VCG` collapses to **`30.7%`** of $W^*$ (`33.3%` core violation) vs `NearestVCG_Core` **`64.0%`** |
| **Honest Negative Result (Shading)** | Under 3-round best-response shading at $\alpha=1.2$, `NearestVCG_BR_Eq` drops to **`54.6%`** vs truthful `VCG` **`93.6%`** |
| **Honest Negative Result (OOD Crash)** | Under `0.5×` demand crash, `LearnedAMA` welfare drops to **`84.6%`** (vs `VCG` **`100.0%`**) |

![WDP Scaling and Ablation](reports/figures/fig1_wdp_scaling_ablation.png)

![Revenue-Welfare Frontier](reports/figures/fig2_revenue_welfare_frontier.png)

---

## Architecture

```text
combinatorial-core-auction-engine/
├── src/comb_auction/
│   ├── cpp/wdp_core.cpp      # C++17 + pybind11 exact WDP (multi-word uint64_t bitsets,
│   │                         # Sinha-Zoltners MCKP LP bound, dynamic 1/rem_r surrogate,
│   │                         # zero-copy VCG, Roberts AMA, & Core separation oracle)
│   ├── types.py              # AuctionInstance, WDPResult, MechanismOutcome
│   ├── generators.py         # CATS-inspired multi-regime suites + Ausubel-Milgrom sweep
│   ├── wdp.py                # Unified solver wrapper (cpp17, highs_milp, python_bnb, greedy)
│   ├── mechanisms.py         # GreedyRatio, FirstPrice (truth/shaded), VCG, VCG_Reserve,
│   │                         # MRC_Core, NearestVCG/Zero/Mid Core, LearnedAMA
│   ├── learning.py           # Zero-leakage Ridge/HGB contextual reserves & Learned AMA
│   ├── auditing.py           # Feasibility, IR, blocking-coalition oracle, epsilon-IC regret,
│   │                         # best-response dynamics, shill-bidding attack, fairness Gini
│   └── stats.py              # Bootstrap 95% CI & paired t-tests
├── experiments/
│   ├── exp_wdp_benchmark.py  # Exact parity, scaling, pruning ablation & NP-hard frontier
│   ├── exp_mechanism_study.py# 5 regimes x 20 held-out tests x 9 mechanisms + 95% CI
│   ├── exp_stress_tests.py   # Complementarity collapse, shill-bidding, OOD shift, ablations
│   ├── render_artifacts.py   # Generates 5 PNG figures + dashboard/index.html (<300 KB)
│   ├── generate_docx.py      # Vietnamese executive Word report generator (python-docx)
│   └── run_all.py            # End-to-end orchestrator
├── tests/                    # 19 pytest checks (exact parity, axioms, DSIC, zero-leakage, artifacts)
├── reports/                  # CSV/JSON experimental outputs + figures/*.png
├── dashboard/index.html      # Interactive Plotly CDN audit dashboard (39.8 KB)
├── Dockerfile                # Reproducible Linux build (g++ + Python 3.11)
└── .github/workflows/ci.yml  # Automated C++17 build, pytest & dashboard budget check
```

---

## Quickstart & Reproducibility

### Local Build (Python 3.10+ & C++17 compiler)

```bash
python -m pip install --upgrade pip setuptools wheel pybind11
python -m pip install --no-build-isolation -e ".[test]"

# Verify compiled C++17 extension
python -c "from comb_auction import CPP_AVAILABLE; assert CPP_AVAILABLE; print('OK')"

# Run complete test suite (exact parity, mechanism axioms, DSIC, core stability, artifacts)
python -m pytest -v

# Reproduce all experiments, figures, and interactive dashboard
python -m experiments.run_all
```

### Docker

```bash
docker build -t combinatorial-core-auction-engine .
docker run --rm combinatorial-core-auction-engine
```

---

## Honest Scope, Limitations & Data Transparency

- **Data Provenance:** Experiments use mathematically specified **CATS-inspired synthetic auction benchmarks** with known private ground-truth valuations so exact truthfulness ($\epsilon$-IC regret), coalition core violations, and shill-bidding attacks can be audited analytically—no scraped or proprietary bid logs are used.
- **Core-Selecting Incentive Vulnerability:** Eliminating blocking coalitions destroys dominant-strategy truthfulness; iterated best-response shading significantly erodes seller revenue relative to truthful pricing.
- **OOD Reserve Risk:** Contextual reserve pricing and learned AMA weights trained on baseline demand degrade allocative welfare during steep downward demand shocks (`0.5×` crash).
- **Exponential BnB Frontier:** While C++17 Branch-and-Bound outperforms HiGHS MILP by `13.8×–640×` on `N=6..28, R=4..7`, the speedup ratio shrinks monotonically as problem size grows (`136× → 117× → 95× → 32× → 13.8×`), approaching the regime where MIP branch-and-cut overtakes raw BnB.

---

## References

- Ausubel, L. M., & Milgrom, P. (2006). *The lovely but lonely Vickrey auction*. In *Combinatorial Auctions*.
- Day, R., & Raghavan, S. (2007). *Fair payments for efficient allocations in public sector combinatorial auctions*. Management Science.
- Day, R., & Cramton, P. (2012). *Quadratic core-selecting payment rules for combinatorial auctions*. Operations Research.
- Roberts, K. (1979). *The characterization of implementable choice rules*.
- Sinha, P., & Zoltners, A. A. (1979). *The multiple-choice knapsack problem*. Operations Research.
- Curry, M. J., Sandholm, T., & Dickerson, J. P. (2022). *Differentiable economics for randomized affine maximizer auctions*.

## License

MIT License — © 2026 Nguyễn Viết Trường Toàn.
