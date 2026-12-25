from __future__ import annotations

from experiments.exp_mechanism_study import run_mechanism_study
from experiments.exp_stress_tests import run_stress_tests
from experiments.exp_wdp_benchmark import run_wdp_benchmark
from experiments.render_artifacts import render_all_artifacts


def main() -> None:
    print("=== [1/4] WDP C++17 Parity, Scaling & Ablation Benchmark ===")
    run_wdp_benchmark()
    print("=== [2/4] Multi-Regime Mechanism Comparison (Zero-Leakage + 95% CI) ===")
    run_mechanism_study()
    print("=== [3/4] Stress Tests & Ablations ===")
    run_stress_tests()
    print("=== [4/4] Render Publication Figures & Interactive Dashboard ===")
    render_all_artifacts()
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
