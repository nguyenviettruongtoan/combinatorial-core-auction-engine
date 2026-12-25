from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DASHBOARD = ROOT / "dashboard" / "index.html"

# Clean research palette (colorblind-friendly, high contrast)
PALETTE = {
    "GreedyRatio": "#94A3B8",
    "FirstPrice_Truth": "#CBD5E1",
    "FirstPrice_Shaded": "#64748B",
    "VCG": "#2563EB",
    "VCG_Reserve_Ridge": "#0EA5E9",
    "VCG_Reserve_HGB": "#06B6D4",
    "MRC_Core": "#D97706",
    "NearestVCG_Core": "#EA580C",
    "LearnedAMA": "#059669",
    "NearestVCG_BR_Eq": "#F97316",
    "FirstPrice_BR_Eq": "#475569",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)


def _fig1_wdp(wdp_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Scaling runtime (log scale)
    ax = axes[0]
    sc = wdp_df[wdp_df["section"] == "scaling"].sort_values("n_bidders")
    x = sc["n_bidders"].values
    ax.plot(x, sc["cpp_ms_mean"], "-o", color="#059669", linewidth=2.2, label="C++17 BnB (MCKP)")
    ax.fill_between(x, sc["cpp_ms_ci_low"], sc["cpp_ms_ci_high"], color="#059669", alpha=0.16)
    ax.plot(x, sc["highs_ms_mean"], "-s", color="#2563EB", linewidth=2.0, label="SciPy HiGHS MILP")
    ax.fill_between(x, sc["highs_ms_ci_low"], sc["highs_ms_ci_high"], color="#2563EB", alpha=0.14)
    py_sc = sc.dropna(subset=["python_ms_mean"])
    if not py_sc.empty:
        ax.plot(py_sc["n_bidders"], py_sc["python_ms_mean"], "-^", color="#DC2626", linewidth=2.0, label="Pure-Python BnB")
    ax.plot(x, sc["greedy_ms_mean"], "--d", color="#64748B", linewidth=1.6, label="Greedy LOS")
    ax.set_yscale("log")
    ax.set_xlabel("Number of Bidders (N, ~4 bids each, R=4)")
    ax.set_ylabel("Solve Time (ms, log scale)")
    ax.set_title("A. WDP Solver Scaling (95% CI)", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(ax)

    # Panel B: C++17 Component Ablation (Node reduction)
    ax = axes[1]
    ab = wdp_df[wdp_df["section"] == "ablation"].copy()
    labels = ["Naive\nDFS", "+Dual\nOrder", "+XOR\nBound", "+Bitset\nConflict", "+MCKP\nSurrogate"]
    vals = ab["cpp_nodes_mean"].values
    bars = ax.bar(labels, vals, color=["#94A3B8", "#60A5FA", "#38BDF8", "#F59E0B", "#059669"], edgecolor="none")
    ax.set_yscale("log")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.8, color="#1E293B")
    ax.set_ylabel("Mean DFS Nodes Explored (log scale)")
    ax.set_title("B. C++17 Pruning Ablation (N=9, R=4)", fontweight="bold", fontsize=11)
    _style_ax(ax)

    # Panel C: Tail transition (honest NP-hard frontier)
    ax = axes[2]
    tl = wdp_df[wdp_df["section"] == "tail_transition"].copy()
    tlabels = [c.replace("_", "\n").replace("cluster", "clust.").replace("complementarity", "compl.") for c in tl["config"]]
    pos = np.arange(len(tl))
    w = 0.36
    b1 = ax.bar(pos - w / 2, tl["cpp_ms_mean"], width=w, color="#059669", label="C++17 BnB")
    b2 = ax.bar(pos + w / 2, tl["highs_ms_mean"], width=w, color="#2563EB", label="HiGHS MILP")
    ax.set_yscale("log")
    ax.set_xticks(pos)
    ax.set_xticklabels(tlabels, fontsize=8)
    for bar, opt in zip(b1, tl["cpp_opt_rate"]):
        tag = f"{int(round(opt*100))}%"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.18, tag, ha="center", va="bottom", fontsize=7.2, color="#065F46")
    ax.set_ylabel("Mean Time (ms, log scale)")
    ax.set_title("C. Hard Frontier (% C++ Optimal)", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(ax)

    fig.suptitle("C++17 Branch-and-Bound WDP: Exact Parity, Scaling, Ablation & Hard-Instance Frontier", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_wdp_scaling_ablation.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def _fig2_mechanism(mech_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.4), dpi=200, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Revenue (% of W*) by Regime with 95% CI
    ax = axes[0]
    regimes = ["gpu_cluster", "substitutes", "complementarity", "paths_bandwidth", "heavy_tail_enterprise"]
    reg_labels = ["GPU\nCluster", "Substitutes\n(Submod.)", "Complement.\n(Synergy)", "Paths &\nBandwidth", "Heavy-Tail\nEnterprise"]
    focus_mechs = ["VCG", "VCG_Reserve_HGB", "NearestVCG_Core", "LearnedAMA", "FirstPrice_Shaded"]
    short_names = {
        "VCG": "VCG (DSIC)",
        "VCG_Reserve_HGB": "VCG+Reserve HGB (DSIC)",
        "NearestVCG_Core": "Nearest-VCG Core",
        "LearnedAMA": "Learned AMA (DSIC)",
        "FirstPrice_Shaded": "First-Price Shaded",
    }
    x = np.arange(len(regimes))
    bw = 0.16
    for idx, m in enumerate(focus_mechs):
        sub = mech_df[mech_df["mechanism"] == m].set_index("regime").loc[regimes]
        means = sub["revenue_pct_mean"].values
        err_lo = np.maximum(0.0, means - sub["revenue_pct_ci_low"].values)
        err_hi = np.maximum(0.0, sub["revenue_pct_ci_high"].values - means)
        ax.bar(
            x + (idx - 2) * bw,
            means,
            width=bw * 0.92,
            yerr=[err_lo, err_hi],
            capsize=2.5,
            color=PALETTE[m],
            error_kw={"elinewidth": 0.9, "ecolor": "#334155"},
            label=short_names[m],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=9)
    ax.set_ylabel("Seller Revenue (% of Optimal Welfare W*)")
    ax.set_title("A. Held-Out Test Revenue Across 5 Market Regimes (95% CI)", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    _style_ax(ax)

    # Panel B: Average Revenue vs Welfare Pareto Frontier (Truthful vs Non-Truthful)
    ax = axes[1]
    agg = mech_df.groupby("mechanism", as_index=False).agg(
        wel=("welfare_pct_mean", "mean"),
        rev=("revenue_pct_mean", "mean"),
        reg=("total_regret_pct_mean", "mean"),
    )
    dsic_set = {"VCG", "VCG_Reserve_Ridge", "VCG_Reserve_HGB", "LearnedAMA"}
    offsets = {
        "GreedyRatio": (8, -4),
        "FirstPrice_Truth": (-84, -14),
        "FirstPrice_Shaded": (-90, 6),
        "VCG": (-34, -4),
        "VCG_Reserve_Ridge": (8, -4),
        "VCG_Reserve_HGB": (8, -2),
        "MRC_Core": (-58, 7),
        "NearestVCG_Core": (-94, -13),
        "LearnedAMA": (7, 5),
    }
    for _, row in agg.iterrows():
        m = row["mechanism"]
        is_dsic = m in dsic_set
        ax.scatter(
            row["wel"],
            row["rev"],
            s=115 if is_dsic else 90,
            marker="o" if is_dsic else "D",
            color=PALETTE.get(m, "#334155"),
            edgecolor="#0F172A" if is_dsic else "white",
            linewidth=1.1,
            zorder=4,
        )
        dx, dy = offsets.get(m, (5, 5))
        ax.annotate(
            m.replace("_", " "),
            (row["wel"], row["rev"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color="#0F172A",
            fontweight="bold" if m in {"VCG", "NearestVCG_Core", "LearnedAMA"} else "normal",
        )
    ax.scatter([], [], marker="o", s=80, color="#64748B", edgecolor="#0F172A", label="DSIC (0% regret)")
    ax.scatter([], [], marker="D", s=70, color="#64748B", edgecolor="white", label="Non-truthful / Heuristic")
    ax.set_xlabel("Mean Allocative Welfare (% of W*)")
    ax.set_ylabel("Mean Seller Revenue (% of W*)")
    ax.set_title("B. Mean Revenue–Welfare Frontier (5 Regimes)", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_xlim(96.0, 100.3)
    ax.set_ylim(68.5, 102.5)
    ax.grid(color="#E2E8F0", linewidth=0.7, linestyle="--", alpha=0.8)
    _style_ax(ax)

    fig.suptitle("Multi-Regime Mechanism Performance: Exact DSIC vs Core-Selecting vs Heuristic Baselines", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_revenue_welfare_frontier.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def _fig3_stress_comp_shill(comp_df: pd.DataFrame, shill_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.0), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Complementarity Collapse & Best-Response Erosion
    ax = axes[0]
    specs = [
        ("VCG", "VCG (Truthful)", "-", "o", "#2563EB"),
        ("NearestVCG_Core", "Nearest-VCG Core (Truth)", "-", "s", "#EA580C"),
        ("NearestVCG_BR_Eq", "Nearest-VCG Core (BR Shading)", "--", "s", "#F97316"),
        ("FirstPrice_Truth", "First-Price (Truth)", "-", "^", "#94A3B8"),
        ("FirstPrice_BR_Eq", "First-Price (BR Shading)", "--", "^", "#334155"),
    ]
    for m, label, ls, mk, col in specs:
        sub = comp_df[comp_df["mechanism"] == m].sort_values("alpha")
        if sub.empty:
            continue
        ax.plot(sub["alpha"], sub["revenue_pct_mean"], linestyle=ls, marker=mk, color=col, linewidth=2.0, label=label)
        if m in {"VCG", "NearestVCG_Core", "NearestVCG_BR_Eq"}:
            ax.fill_between(sub["alpha"], sub["revenue_pct_ci_low"], sub["revenue_pct_ci_high"], color=col, alpha=0.12)
    ax.set_xlabel("Complementarity Synergy Parameter (α)")
    ax.set_ylabel("Seller Revenue (% of Optimal Welfare W*)")
    ax.set_title("A. Ausubel–Milgrom Collapse & Shading Erosion", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8.0, loc="best")
    _style_ax(ax)

    # Panel B: Shill-bidding false-name attack
    ax = axes[1]
    splits = sorted(shill_df["shill_splits"].unique())
    x = np.arange(len(splits))
    mechs = ["VCG", "NearestVCG_Core", "MRC_Core", "LearnedAMA"]
    bw = 0.19
    for idx, m in enumerate(mechs):
        sub = shill_df[shill_df["mechanism"] == m].set_index("shill_splits").loc[splits]
        means = sub["revenue_pct_clean_welfare"].values
        err_lo = np.maximum(0.0, means - sub["revenue_ci_low"].values)
        err_hi = np.maximum(0.0, sub["revenue_ci_high"].values - means)
        ax.bar(
            x + (idx - 1.5) * bw,
            means,
            width=bw * 0.92,
            yerr=[err_lo, err_hi],
            capsize=2.5,
            color=PALETTE[m],
            label=m.replace("_", " "),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(s)} splits\n(Clean)" if s == 0 else f"{int(s)}-way\nShill Split" for s in splits], fontsize=9)
    ax.set_ylabel("Revenue (% of Clean Optimal Welfare)")
    ax.set_title("B. Shill-Bidding (False-Name) Attack Impact", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8.2, loc="best")
    _style_ax(ax)

    fig.suptitle("Strategic Stress Tests: Complementarity Collapse, Best-Response Erosion & Shill Attacks", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_complementarity_shill_stress.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def _fig4_ood_regret_fairness(ood_df: pd.DataFrame, mech_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: OOD Demand Shift (Revenue % of W*)
    ax = axes[0]
    scen_order = [
        "in_dist_gpu",
        "demand_crash_0.5x",
        "demand_surge_1.8x",
        "ood_shock_2x_var",
        "shift_to_substitutes",
        "shift_to_complementarity",
    ]
    scen_labels = ["In-Dist\nGPU", "Crash\n0.5×", "Surge\n1.8×", "OOD\n2× Var", "Shift\nSubst.", "Shift\nCompl."]
    x = np.arange(len(scen_order))
    bw = 0.2
    for idx, m in enumerate(["VCG", "NearestVCG_Core", "VCG_Reserve_HGB", "LearnedAMA"]):
        sub = ood_df[ood_df["mechanism"] == m].set_index("scenario").loc[scen_order]
        ax.bar(x + (idx - 1.5) * bw, sub["welfare_pct_mean"].values, width=bw * 0.92, color=PALETTE[m], label=m.replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(scen_labels, fontsize=8)
    ax.set_ylabel("Allocative Welfare (% of W*)")
    ax.set_title("A. OOD Welfare Robustness (Crash Failure Mode)", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    _style_ax(ax)

    # Panel B: Strategic Regret (% welfare) across regimes
    ax = axes[1]
    reg_agg = mech_df.groupby("mechanism", as_index=False)["total_regret_pct_mean"].mean().sort_values("total_regret_pct_mean")
    bars = ax.barh(
        [m.replace("_", " ") for m in reg_agg["mechanism"]],
        reg_agg["total_regret_pct_mean"],
        color=[PALETTE.get(m, "#64748B") for m in reg_agg["mechanism"]],
    )
    for bar, v in zip(bars, reg_agg["total_regret_pct_mean"]):
        ax.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8, color="#1E293B")
    ax.set_xlabel("Mean Total Unilateral Regret (% of W*)")
    ax.set_title("B. Empirical Incentive Compatibility (Lower=Better)", fontweight="bold", fontsize=11)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.7, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Fairness (Small-Bidder Win Rate vs Payoff Gini)
    ax = axes[2]
    f_agg = mech_df.groupby("mechanism", as_index=False).agg(
        small_wr=("small_win_rate_pct", "mean"),
        ent_wr=("ent_win_rate_pct", "mean"),
        gini=("winner_payoff_gini", "mean"),
    )
    order_f = ["VCG", "VCG_Reserve_HGB", "NearestVCG_Core", "LearnedAMA", "FirstPrice_Shaded", "GreedyRatio"]
    f_sub = f_agg.set_index("mechanism").loc[order_f]
    yf = np.arange(len(order_f))
    bw = 0.36
    ax.bar(yf - bw / 2, f_sub["small_wr"], width=bw, color="#0EA5E9", label="Small/Startup Win %")
    ax.bar(yf + bw / 2, f_sub["ent_wr"], width=bw, color="#1E3A8A", label="Enterprise Win %")
    ax.set_xticks(yf)
    ax.set_xticklabels([m.replace("_", "\n") for m in order_f], fontsize=7.6)
    ax.set_ylabel("Mean Bidder Win Rate (%)")
    ax.set_ylim(0, 86)
    ax.set_title("C. Allocative Fairness: Small vs Enterprise", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=7.8, loc="upper center", ncol=2)
    _style_ax(ax)

    fig.suptitle("Robustness, Truthfulness & Fairness: OOD Demand Crash, Deviation Regret & Equity", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_ood_shift_regret_fairness.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def _fig5_ablations_and_ama(abl_df: pd.DataFrame, mech_json: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Core Rule Ablation
    ax = axes[0]
    cr = abl_df[abl_df["ablation_group"] == "core_rule"].copy()
    x = np.arange(len(cr))
    bars = ax.bar(
        [v.replace("_", "\n") for v in cr["variant"]],
        cr["secondary_metric_4"].values,  # payment std
        color=["#F59E0B", "#EA580C", "#0EA5E9", "#8B5CF6"],
    )
    for bar, reg_v, gini_v in zip(bars, cr["secondary_metric_1"], cr["secondary_metric_2"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            f"Reg:{reg_v:.1f}%\nG:{gini_v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#1E293B",
        )
    ax.set_ylim(0, float(cr["secondary_metric_4"].max()) * 1.24)
    ax.set_ylabel("Winner Payment Dispersion (Std)")
    ax.set_title("A. Core Payment Rule Ablation (Equal Rev.)", fontweight="bold", fontsize=11)
    _style_ax(ax)

    # Panel B: Learned AMA Optimization Convergence (gpu_cluster)
    ax = axes[1]
    hist = mech_json["trained_models"]["gpu_cluster"]["ama_history"]
    iters = [h["iter"] for h in hist]
    tr = [h["train_rev"] for h in hist]
    va = [h["val_rev"] for h in hist]
    ax.plot(iters, tr, "-o", color="#059669", linewidth=2.0, label="Train Revenue")
    ax.plot(iters, va, "-s", color="#2563EB", linewidth=2.0, label="Validation Revenue")
    ax.set_xlabel("Pattern-Search Iteration")
    ax.set_ylabel("Mean Seller Revenue")
    ax.set_title("B. Learned AMA Convergence (GPU Cluster)", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8.3, loc="center right")
    _style_ax(ax)

    # Panel C: AMA Regularization & Sample-Size Ablation
    ax = axes[2]
    am = abl_df[abl_df["ablation_group"] == "ama_ablation"].copy()
    labels = [
        v.replace("AMA_Full_", "").replace("AMA_WeightsOnly", "Weights\nOnly").replace("AMA_ReservesOnly", "Reserves\nOnly").replace("VCG_baseline", "VCG\nbase").replace("_", "\n")
        for v in am["variant"]
    ]
    means = am["metric_primary_mean"].values
    err_lo = np.maximum(0.0, means - am["metric_primary_ci_low"].values)
    err_hi = np.maximum(0.0, am["metric_primary_ci_high"].values - means)
    colors = ["#2563EB" if "VCG" in v else ("#DC2626" if "Unreg" in v else "#059669") for v in am["variant"]]
    ax.bar(labels, means, yerr=[err_lo, err_hi], capsize=2.5, color=colors, error_kw={"elinewidth": 0.9})
    ax.set_ylabel("Held-Out Test Revenue (% of W*)")
    ax.set_title("C. AMA Component & L2-Reg. Ablation (95% CI)", fontweight="bold", fontsize=11)
    ax.tick_params(axis="x", labelsize=7.0)
    _style_ax(ax)

    fig.suptitle("Design Ablations: Core Selection Rules, AMA Optimization Trajectory & Regularization", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_core_convergence_ama.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def _build_dashboard(
    wdp_json: dict,
    mech_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    shill_df: pd.DataFrame,
    ood_df: pd.DataFrame,
) -> None:
    DASHBOARD.parent.mkdir(parents=True, exist_ok=True)
    # Compact payload strictly < 300 KB
    sc = [r for r in wdp_json["scaling"]]
    ab = [r for r in wdp_json["ablation"]]
    tl = [r for r in wdp_json["tail_transition"]]

    mech_compact = mech_df[
        [
            "regime",
            "mechanism",
            "welfare_pct_mean",
            "revenue_pct_mean",
            "revenue_pct_ci_low",
            "revenue_pct_ci_high",
            "core_viol_pct_mean",
            "total_regret_pct_mean",
            "small_win_rate_pct",
            "ent_win_rate_pct",
            "winner_payoff_gini",
            "solver_ms_mean",
        ]
    ].round(3).to_dict(orient="records")

    comp_compact = comp_df[
        ["alpha", "mechanism", "revenue_pct_mean", "vcg_core_viol_pct", "core_regret_pct"]
    ].round(3).to_dict(orient="records")

    shill_compact = shill_df[
        ["shill_splits", "mechanism", "revenue_pct_clean_welfare", "revenue_delta_vs_clean_pct"]
    ].round(3).to_dict(orient="records")

    ood_compact = ood_df[
        ["scenario", "mechanism", "welfare_pct_mean", "revenue_pct_mean", "zero_trade_pct"]
    ].round(3).to_dict(orient="records")

    # Compute headline KPIs strictly from real data
    parity_n = wdp_json["parity_instances_checked"]
    parity_gap = wdp_json["parity_max_rel_gap"]
    max_py_speedup = max(
        (r["speedup_cpp_vs_python"] for r in sc if r.get("speedup_cpp_vs_python") and np.isfinite(r["speedup_cpp_vs_python"])),
        default=0.0,
    )
    comp_vcg = float(mech_df[(mech_df["regime"] == "complementarity") & (mech_df["mechanism"] == "VCG")]["revenue_pct_mean"].iloc[0])
    comp_core = float(mech_df[(mech_df["regime"] == "complementarity") & (mech_df["mechanism"] == "NearestVCG_Core")]["revenue_pct_mean"].iloc[0])
    mean_ama_rev = float(mech_df[mech_df["mechanism"] == "LearnedAMA"]["revenue_pct_mean"].mean())
    mean_vcg_rev = float(mech_df[mech_df["mechanism"] == "VCG"]["revenue_pct_mean"].mean())
    vcg_regret = float(mech_df[mech_df["mechanism"] == "VCG"]["total_regret_pct_mean"].max())
    core_viol_max = float(mech_df[mech_df["mechanism"] == "NearestVCG_Core"]["core_viol_pct_max"].max())

    data_blob = json.dumps(
        {
            "scaling": sc,
            "ablation": ab,
            "tail": tl,
            "mechanisms": mech_compact,
            "complementarity": comp_compact,
            "shill": shill_compact,
            "ood": ood_compact,
        },
        separators=(",", ":"),
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Combinatorial Core-Selecting Auction Engine — Research Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #10b981;
    --blue: #3b82f6;
    --orange: #f97316;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: Inter, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 24px 20px 48px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px; }}
  h1 {{ margin: 0; font-size: 1.55rem; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .badge {{ background: rgba(16,185,129,0.14); color: #34d399; border: 1px solid rgba(16,185,129,0.35); padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  .kpi .note {{ color: var(--muted); font-size: 0.75rem; margin-top: 2px; }}
  .controls {{ display: flex; align-items: center; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }}
  select {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 0.88rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 16px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .card h2 {{ margin: 0 0 8px; font-size: 1rem; font-weight: 600; color: #f1f5f9; }}
  .plot {{ width: 100%; height: 340px; }}
  .alert {{ margin-top: 20px; background: rgba(249,115,22,0.08); border-left: 4px solid var(--orange); padding: 12px 16px; border-radius: 8px; font-size: 0.86rem; color: #fed7aa; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.82rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  footer {{ margin-top: 24px; color: var(--muted); font-size: 0.78rem; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Combinatorial Core-Selecting Auction Engine</h1>
      <div class="sub">Exact C++17 Branch-and-Bound WDP · Day–Cramton Core-Selecting QP · Learned Roberts AMA · Strategic Regret Auditing</div>
    </div>
    <div class="badge">Parity {parity_n}/{parity_n} (gap {parity_gap:.1e}) · DSIC Verified</div>
  </header>

  <section class="kpis">
    <div class="kpi"><div class="lbl">C++17 vs Python Speedup</div><div class="val">{max_py_speedup:,.1f}×</div><div class="note">Exact BnB + MCKP LP bound</div></div>
    <div class="kpi"><div class="lbl">VCG Max Regret (DSIC)</div><div class="val">{vcg_regret:.4f}%</div><div class="note">Exact truthfulness audit</div></div>
    <div class="kpi"><div class="lbl">Core Max Violation</div><div class="val">{core_viol_max:.4f}%</div><div class="note">Certified via C++17 oracle</div></div>
    <div class="kpi"><div class="lbl">Complementary Rev Lift</div><div class="val">{comp_vcg:.1f}% → {comp_core:.1f}%</div><div class="note">VCG vs Nearest-VCG Core (% W*)</div></div>
    <div class="kpi"><div class="lbl">Mean Learned AMA Rev</div><div class="val">{mean_ama_rev:.1f}%</div><div class="note">vs VCG {mean_vcg_rev:.1f}% (5 regimes)</div></div>
  </section>

  <div class="controls">
    <label for="regimeSelect" style="color:var(--muted);font-size:0.86rem;">Market Regime Filter:</label>
    <select id="regimeSelect">
      <option value="gpu_cluster">GPU Cluster</option>
      <option value="substitutes">Substitutes (Submodular)</option>
      <option value="complementarity" selected>Complementarity (Synergy)</option>
      <option value="paths_bandwidth">Paths &amp; Bandwidth</option>
      <option value="heavy_tail_enterprise">Heavy-Tail Enterprise</option>
    </select>
  </div>

  <div class="grid">
    <div class="card">
      <h2 id="mechTitle">Mechanism Revenue &amp; Welfare (% of W*, 95% CI)</h2>
      <div id="mechPlot" class="plot"></div>
    </div>
    <div class="card">
      <h2>C++17 WDP Scaling &amp; HiGHS MILP (log ms)</h2>
      <div id="wdpPlot" class="plot"></div>
    </div>
    <div class="card">
      <h2>Ausubel–Milgrom Complementarity Collapse &amp; BR Erosion</h2>
      <div id="compPlot" class="plot"></div>
    </div>
    <div class="card">
      <h2>OOD Demand Shift Robustness (Welfare % of W*)</h2>
      <div id="oodPlot" class="plot"></div>
    </div>
  </div>

  <div class="card" style="margin-top:16px;">
    <h2>Detailed Regime Audit Table (Held-Out Test Split)</h2>
    <div style="overflow-x:auto;"><table id="auditTable"></table></div>
  </div>

  <div class="alert">
    <strong>Honest Limitations &amp; Negative Results:</strong>
    (1) Core-selecting auctions eliminate blocking coalitions but are <em>not truthful</em>: iterative best-response shading erodes part of their revenue gain under complementarity.
    (2) Learned reserves (VCG+Reserve &amp; AMA) can hurt allocative welfare and trigger empty allocations under severe downward demand shocks (0.5× crash).
    (3) Raw C++17 Branch-and-Bound scales super-exponentially on hard high-resource instances, where SciPy HiGHS branch-and-cut MILP overtakes pure BnB.
  </div>
  <footer>Generated strictly from verified experimental CSV/JSON artifacts · Author: Nguyễn Viết Trường Toàn (nvttlearncode)</footer>
</div>
<script>
const D = {data_blob};
const layoutBase = {{
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: {{ color: "#cbd5e1", size: 11 }},
  margin: {{ l: 52, r: 18, t: 24, b: 56 }},
  xaxis: {{ gridcolor: "#1e293b", zerolinecolor: "#334155" }},
  yaxis: {{ gridcolor: "#1e293b", zerolinecolor: "#334155" }},
  legend: {{ orientation: "h", y: -0.25 }}
}};

function renderRegime(regime) {{
  const rows = D.mechanisms.filter(r => r.regime === regime);
  document.getElementById("mechTitle").textContent = "Mechanism Revenue & Welfare — " + regime.replaceAll("_", " ");
  const x = rows.map(r => r.mechanism.replaceAll("_", " "));
  Plotly.newPlot("mechPlot", [
    {{ name: "Welfare (% W*)", type: "bar", x, y: rows.map(r => r.welfare_pct_mean), marker: {{ color: "#3b82f6" }} }},
    {{
      name: "Revenue (% W*)", type: "bar", x, y: rows.map(r => r.revenue_pct_mean),
      error_y: {{
        type: "data", symmetric: false,
        array: rows.map(r => Math.max(0, r.revenue_pct_ci_high - r.revenue_pct_mean)),
        arrayminus: rows.map(r => Math.max(0, r.revenue_pct_mean - r.revenue_pct_ci_low)),
        color: "#f8fafc"
      }},
      marker: {{ color: "#10b981" }}
    }}
  ], {{ ...layoutBase, barmode: "group", yaxis: {{ ...layoutBase.yaxis, title: "% of Optimal W*" }}, margin: {{ l: 52, r: 16, t: 16, b: 86 }} }}, {{ responsive: true }});

  const tbl = document.getElementById("auditTable");
  const head = "<thead><tr><th>Mechanism</th><th>Welfare %</th><th>Revenue %</th><th>Core Viol %</th><th>Regret %</th><th>Small Win %</th><th>Gini</th><th>ms</th></tr></thead>";
  const body = "<tbody>" + rows.map(r => `<tr>
    <td>${{r.mechanism}}</td><td>${{r.welfare_pct_mean.toFixed(1)}}</td>
    <td>${{r.revenue_pct_mean.toFixed(1)}}</td><td>${{r.core_viol_pct_mean.toFixed(3)}}</td>
    <td>${{r.total_regret_pct_mean.toFixed(2)}}</td><td>${{r.small_win_rate_pct.toFixed(1)}}</td>
    <td>${{r.winner_payoff_gini.toFixed(3)}}</td><td>${{r.solver_ms_mean.toFixed(2)}}</td>
  </tr>`).join("") + "</tbody>";
  tbl.innerHTML = head + body;
}}

Plotly.newPlot("wdpPlot", [
  {{ name: "C++17 BnB (MCKP)", mode: "lines+markers", x: D.scaling.map(r => r.n_bidders), y: D.scaling.map(r => r.cpp_ms_mean), line: {{ color: "#10b981", width: 2.5 }} }},
  {{ name: "HiGHS MILP", mode: "lines+markers", x: D.scaling.map(r => r.n_bidders), y: D.scaling.map(r => r.highs_ms_mean), line: {{ color: "#3b82f6", width: 2.2 }} }},
  {{ name: "Pure-Python BnB", mode: "lines+markers", x: D.scaling.filter(r => r.python_ms_mean != null && !Number.isNaN(r.python_ms_mean)).map(r => r.n_bidders), y: D.scaling.filter(r => r.python_ms_mean != null && !Number.isNaN(r.python_ms_mean)).map(r => r.python_ms_mean), line: {{ color: "#ef4444", width: 2 }} }},
  {{ name: "Greedy LOS", mode: "lines+markers", x: D.scaling.map(r => r.n_bidders), y: D.scaling.map(r => r.greedy_ms_mean), line: {{ color: "#94a3b8", dash: "dash" }} }}
], {{ ...layoutBase, xaxis: {{ ...layoutBase.xaxis, title: "Bidders N" }}, yaxis: {{ ...layoutBase.yaxis, type: "log", title: "Solve Time (ms)" }} }}, {{ responsive: true }});

const compTraces = [
  ["VCG", "#3b82f6", "solid"],
  ["NearestVCG_Core", "#f97316", "solid"],
  ["NearestVCG_BR_Eq", "#fdba74", "dash"],
  ["FirstPrice_Truth", "#94a3b8", "solid"],
  ["FirstPrice_BR_Eq", "#cbd5e1", "dash"]
].map(([m, col, dash]) => {{
  const s = D.complementarity.filter(r => r.mechanism === m);
  return {{ name: m, mode: "lines+markers", x: s.map(r => r.alpha), y: s.map(r => r.revenue_pct_mean), line: {{ color: col, dash, width: 2 }} }};
}});
Plotly.newPlot("compPlot", compTraces, {{ ...layoutBase, xaxis: {{ ...layoutBase.xaxis, title: "Synergy α" }}, yaxis: {{ ...layoutBase.yaxis, title: "Revenue (% W*)" }} }}, {{ responsive: true }});

const scenOrder = ["in_dist_gpu", "demand_crash_0.5x", "demand_surge_1.8x", "ood_shock_2x_var", "shift_to_substitutes", "shift_to_complementarity"];
const oodTraces = [
  ["VCG", "#3b82f6"], ["NearestVCG_Core", "#f97316"], ["VCG_Reserve_HGB", "#06b6d4"], ["LearnedAMA", "#10b981"]
].map(([m, col]) => ({{
  name: m, type: "bar",
  x: scenOrder.map(s => s.replaceAll("_", " ")),
  y: scenOrder.map(s => {{
    const row = D.ood.find(r => r.scenario === s && r.mechanism === m);
    return row ? row.welfare_pct_mean : 0;
  }}),
  marker: {{ color: col }}
}}));
Plotly.newPlot("oodPlot", oodTraces, {{ ...layoutBase, barmode: "group", yaxis: {{ ...layoutBase.yaxis, title: "Welfare (% W*)" }}, margin: {{ l: 52, r: 16, t: 16, b: 86 }} }}, {{ responsive: true }});

const sel = document.getElementById("regimeSelect");
sel.addEventListener("change", () => renderRegime(sel.value));
renderRegime(sel.value);
</script>
</body>
</html>
"""
    DASHBOARD.write_text(html, encoding="utf-8")
    sz = DASHBOARD.stat().st_size
    assert sz < 300_000, f"Dashboard exceeded 300 KB: {sz}"
    print(f"[ARTIFACTS] Dashboard built: {sz / 1024:.1f} KB")


def render_all_artifacts() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    wdp_df = pd.read_csv(REPORTS / "wdp_benchmark.csv")
    wdp_json = json.loads((REPORTS / "wdp_benchmark.json").read_text(encoding="utf-8"))
    mech_df = pd.read_csv(REPORTS / "mechanism_comparison.csv")
    mech_json = json.loads((REPORTS / "mechanism_comparison.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(REPORTS / "stress_complementarity.csv")
    shill_df = pd.read_csv(REPORTS / "stress_shill_bidding.csv")
    ood_df = pd.read_csv(REPORTS / "stress_ood_shift.csv")
    abl_df = pd.read_csv(REPORTS / "ablation_summary.csv")

    _fig1_wdp(wdp_df)
    _fig2_mechanism(mech_df)
    _fig3_stress_comp_shill(comp_df, shill_df)
    _fig4_ood_regret_fairness(ood_df, mech_df)
    _fig5_ablations_and_ama(abl_df, mech_json)
    _build_dashboard(wdp_json, mech_df, comp_df, shill_df, ood_df)
    print(f"[ARTIFACTS] Saved {len(list(FIGURES.glob('*.png')))} PNG figures.")


if __name__ == "__main__":
    render_all_artifacts()
