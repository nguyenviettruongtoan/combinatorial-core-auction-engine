from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from comb_auction import (
    CPP_AVAILABLE,
    generate_instance,
    solve_wdp_cpp,
    solve_wdp_greedy,
    solve_wdp_highs,
    solve_wdp_python_bnb,
)
from comb_auction.stats import summarize_with_ci

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def run_wdp_benchmark() -> dict:
    assert CPP_AVAILABLE, "C++17 extension must be loaded for WDP benchmark."
    REPORTS.mkdir(parents=True, exist_ok=True)

    # 1. Exact parity audit across 5 regimes x 10 seeds
    regimes = ["gpu_cluster", "substitutes", "complementarity", "paths_bandwidth", "heavy_tail_enterprise"]
    max_rel_gap = 0.0
    n_parity = 0
    for r in regimes:
        for s in range(10):
            inst = generate_instance(r, seed=500 + s * 31, n_bidders=10, n_resources=4, bids_per_bidder=4)
            c_res = solve_wdp_cpp(inst)
            h_res = solve_wdp_highs(inst)
            assert c_res.optimal and h_res.optimal
            rel_gap = abs(c_res.objective - h_res.objective) / max(1.0, abs(h_res.objective))
            max_rel_gap = max(max_rel_gap, rel_gap)
            assert rel_gap <= 1e-6, f"Parity mismatch {r} s={s}: {rel_gap}"
            n_parity += 1

    # 2. Scaling benchmark: C++17 vs Pure-Python BnB vs HiGHS MILP vs GreedyRatio
    scaling_rows: list[dict] = []
    for n_bidders in [6, 8, 10, 12, 14, 16]:
        n_seeds = 10 if n_bidders <= 12 else 8
        cpp_ms, py_ms, highs_ms, grd_ms = [], [], [], []
        cpp_nodes, grd_gap = [], []
        py_opt_rate = []
        cpp_opt_rate = []
        n_bids_list = []
        for s in range(n_seeds):
            inst = generate_instance(
                "gpu_cluster", seed=1000 + n_bidders * 100 + s, n_bidders=n_bidders, n_resources=4, bids_per_bidder=4
            )
            n_bids_list.append(inst.n_bids)

            c_res = solve_wdp_cpp(inst, max_nodes=2_000_000, timeout_ms=2000.0)
            cpp_ms.append(c_res.elapsed_us / 1000.0)
            cpp_nodes.append(c_res.nodes_explored)
            cpp_opt_rate.append(1.0 if c_res.optimal else 0.0)

            h_res = solve_wdp_highs(inst, time_limit_s=5.0)
            highs_ms.append(h_res.elapsed_us / 1000.0)

            g_res = solve_wdp_greedy(inst)
            grd_ms.append(g_res.elapsed_us / 1000.0)
            if h_res.objective > 0:
                grd_gap.append((h_res.objective - g_res.objective) / h_res.objective * 100.0)

            if n_bidders <= 12:
                p_res = solve_wdp_python_bnb(inst, max_nodes=80_000)
                py_ms.append(p_res.elapsed_us / 1000.0)
                py_opt_rate.append(1.0 if p_res.optimal else 0.0)

        c_sum = summarize_with_ci(cpp_ms)
        h_sum = summarize_with_ci(highs_ms)
        g_sum = summarize_with_ci(grd_ms)
        p_sum = summarize_with_ci(py_ms) if py_ms else {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
        scaling_rows.append(
            {
                "section": "scaling",
                "config": f"N={n_bidders}",
                "n_bidders": n_bidders,
                "mean_bids": float(np.mean(n_bids_list)),
                "cpp_ms_mean": c_sum["mean"],
                "cpp_ms_ci_low": c_sum["ci_low"],
                "cpp_ms_ci_high": c_sum["ci_high"],
                "cpp_nodes_mean": float(np.mean(cpp_nodes)),
                "cpp_opt_rate": float(np.mean(cpp_opt_rate)),
                "highs_ms_mean": h_sum["mean"],
                "highs_ms_ci_low": h_sum["ci_low"],
                "highs_ms_ci_high": h_sum["ci_high"],
                "python_ms_mean": p_sum["mean"],
                "python_opt_rate": float(np.mean(py_opt_rate)) if py_opt_rate else float("nan"),
                "greedy_ms_mean": g_sum["mean"],
                "greedy_welfare_gap_pct": float(np.mean(grd_gap)),
                "speedup_cpp_vs_highs": h_sum["mean"] / max(1e-6, c_sum["mean"]),
                "speedup_cpp_vs_python": (
                    p_sum["mean"] / max(1e-6, c_sum["mean"]) if py_ms else float("nan")
                ),
            }
        )

    # 3. C++17 Algorithmic Component Ablation (N=10, R=4, tight instances)
    ablation_configs = [
        ("naive_dfs", False, False, 0),
        ("plus_ordering", True, False, 0),
        ("plus_xor_bound", True, False, 1),
        ("plus_conflict_bits", True, True, 1),
        ("full_mckp_surrogate", True, True, 2),
    ]
    ablation_instances = [
        generate_instance("gpu_cluster", seed=2000 + s, n_bidders=9, n_resources=4, bids_per_bidder=4)
        for s in range(10)
    ]
    ablation_rows: list[dict] = []
    naive_nodes_ref = None
    naive_ms_ref = None
    for cname, use_ord, use_conf, bmode in ablation_configs:
        ms_list, nodes_list, opt_list = [], [], []
        for inst in ablation_instances:
            res = solve_wdp_cpp(
                inst,
                use_ordering=use_ord,
                use_conflict_pruning=use_conf,
                bound_mode=bmode,
                max_nodes=400_000,
                timeout_ms=1500.0,
            )
            ms_list.append(res.elapsed_us / 1000.0)
            nodes_list.append(res.nodes_explored)
            opt_list.append(1.0 if res.optimal else 0.0)
        ms_sum = summarize_with_ci(ms_list)
        n_mean = float(np.mean(nodes_list))
        if naive_nodes_ref is None:
            naive_nodes_ref = n_mean
            naive_ms_ref = ms_sum["mean"]
        ablation_rows.append(
            {
                "section": "ablation",
                "config": cname,
                "n_bidders": 9,
                "mean_bids": float(np.mean([i.n_bids for i in ablation_instances])),
                "cpp_ms_mean": ms_sum["mean"],
                "cpp_ms_ci_low": ms_sum["ci_low"],
                "cpp_ms_ci_high": ms_sum["ci_high"],
                "cpp_nodes_mean": n_mean,
                "cpp_opt_rate": float(np.mean(opt_list)),
                "node_reduction_vs_naive": naive_nodes_ref / max(1.0, n_mean),
                "speedup_vs_naive": naive_ms_ref / max(1e-6, ms_sum["mean"]),
            }
        )

    # 4. Honest NP-hard phase transition / tail-latency stress (larger M & R)
    tail_rows: list[dict] = []
    for n_b, n_r, reg in [
        (16, 4, "complementarity"),
        (18, 5, "gpu_cluster"),
        (20, 6, "gpu_cluster"),
        (24, 6, "substitutes"),
        (28, 7, "substitutes"),
    ]:
        cpp_ms, highs_ms, cpp_opt = [], [], []
        bids_cnt = []
        for s in range(6):
            inst = generate_instance(reg, seed=3000 + n_b * 50 + s, n_bidders=n_b, n_resources=n_r, bids_per_bidder=4)
            bids_cnt.append(inst.n_bids)
            c_res = solve_wdp_cpp(inst, max_nodes=1_000_000, timeout_ms=800.0)
            h_res = solve_wdp_highs(inst, time_limit_s=3.0)
            cpp_ms.append(c_res.elapsed_us / 1000.0)
            highs_ms.append(h_res.elapsed_us / 1000.0)
            cpp_opt.append(1.0 if c_res.optimal else 0.0)
        tail_rows.append(
            {
                "section": "tail_transition",
                "config": f"{reg}_N{n_b}_R{n_r}",
                "n_bidders": n_b,
                "n_resources": n_r,
                "mean_bids": float(np.mean(bids_cnt)),
                "cpp_ms_mean": float(np.mean(cpp_ms)),
                "highs_ms_mean": float(np.mean(highs_ms)),
                "cpp_opt_rate": float(np.mean(cpp_opt)),
                "speedup_cpp_vs_highs": float(np.mean(highs_ms)) / max(1e-6, float(np.mean(cpp_ms))),
            }
        )

    df = pd.concat(
        [pd.DataFrame(scaling_rows), pd.DataFrame(ablation_rows), pd.DataFrame(tail_rows)],
        ignore_index=True,
    )
    df.to_csv(REPORTS / "wdp_benchmark.csv", index=False)

    payload = {
        "parity_instances_checked": n_parity,
        "parity_max_rel_gap": max_rel_gap,
        "scaling": scaling_rows,
        "ablation": ablation_rows,
        "tail_transition": tail_rows,
    }
    (REPORTS / "wdp_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[WDP] Parity OK ({n_parity} instances, max_gap={max_rel_gap:.2e})")
    return payload


if __name__ == "__main__":
    run_wdp_benchmark()
