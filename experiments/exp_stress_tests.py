from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from comb_auction import (
    ContextualReserveModel,
    LearnedAMAModel,
    apply_shill_bidding_attack,
    audit_core_violation,
    audit_strategic_regret,
    compute_fairness_metrics,
    generate_complementarity_sweep_instance,
    generate_dataset,
    generate_instance,
    run_ama,
    run_core_selecting,
    run_first_price,
    run_vcg,
    run_vcg_reserve,
    simulate_best_response_equilibrium,
)
from comb_auction.stats import summarize_with_ci

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def run_stress_tests() -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)

    # 1. Ausubel-Milgrom Complementarity Collapse + Best-Response Shading Erosion
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    comp_rows: list[dict] = []
    for alpha in alphas:
        insts = [
            generate_complementarity_sweep_instance(seed=7000 + int(alpha * 100) + s * 13, alpha=alpha)
            for s in range(18)
        ]
        vcg_r, core_r, mrc_r, fp_r, core_eq_r, fp_eq_r = [], [], [], [], [], []
        vcg_cv, core_reg, fp_reg = [], [], []
        for idx, inst in enumerate(insts):
            v_out = run_vcg(inst)
            w_star = max(1.0, v_out.welfare)
            c_out = run_core_selecting(inst, rule="nearest_vcg")
            m_out = run_core_selecting(inst, rule="mrc")
            f_out = run_first_price(inst, shade_factor=1.0)

            vcg_r.append(v_out.revenue / w_star * 100.0)
            core_r.append(c_out.revenue / w_star * 100.0)
            mrc_r.append(m_out.revenue / w_star * 100.0)
            fp_r.append(f_out.revenue / w_star * 100.0)
            vcg_cv.append(audit_core_violation(inst, v_out) / w_star * 100.0)

            if idx < 8:
                core_reg.append(
                    audit_strategic_regret(
                        inst,
                        lambda ins, rv: run_core_selecting(ins, reported_values=rv, rule="nearest_vcg"),
                        opt_welfare=w_star,
                    )["total_regret_pct_welfare"]
                )
                fp_reg.append(
                    audit_strategic_regret(
                        inst,
                        lambda ins, rv: run_first_price(ins, reported_values=rv, shade_factor=1.0),
                        opt_welfare=w_star,
                    )["total_regret_pct_welfare"]
                )
                eq_c = simulate_best_response_equilibrium(
                    inst,
                    lambda ins, rv: run_core_selecting(ins, reported_values=rv, rule="nearest_vcg"),
                    n_rounds=3,
                )
                eq_f = simulate_best_response_equilibrium(
                    inst,
                    lambda ins, rv: run_first_price(ins, reported_values=rv, shade_factor=1.0),
                    n_rounds=3,
                )
                core_eq_r.append(eq_c["eq_revenue"] / w_star * 100.0)
                fp_eq_r.append(eq_f["eq_revenue"] / w_star * 100.0)

        for label, vals in [
            ("VCG", vcg_r),
            ("MRC_Core", mrc_r),
            ("NearestVCG_Core", core_r),
            ("FirstPrice_Truth", fp_r),
            ("NearestVCG_BR_Eq", core_eq_r),
            ("FirstPrice_BR_Eq", fp_eq_r),
        ]:
            s = summarize_with_ci(vals)
            comp_rows.append(
                {
                    "alpha": alpha,
                    "mechanism": label,
                    "revenue_pct_mean": s["mean"],
                    "revenue_pct_ci_low": s["ci_low"],
                    "revenue_pct_ci_high": s["ci_high"],
                    "vcg_core_viol_pct": float(np.mean(vcg_cv)),
                    "core_regret_pct": float(np.mean(core_reg)),
                    "fp_regret_pct": float(np.mean(fp_reg)),
                }
            )
    pd.DataFrame(comp_rows).to_csv(REPORTS / "stress_complementarity.csv", index=False)
    print("[STRESS] Complementarity sweep done.")

    # 2. Shill-Bidding (False-Name) Attack Stress Test
    shill_train = generate_dataset("complementarity", n_instances=14, base_seed=8100, n_bidders=8, n_resources=4)
    shill_val = generate_dataset("complementarity", n_instances=6, base_seed=8300, n_bidders=8, n_resources=4)
    shill_res = ContextualReserveModel.fit(shill_train, shill_val, model_type="ridge")
    shill_ama = LearnedAMAModel.fit(
        shill_train, shill_val, init_reserves=shill_res.unit_reserves, l2_reg=0.25, n_iters=20, seed=11
    )
    shill_test = generate_dataset("complementarity", n_instances=20, base_seed=8500, n_bidders=8, n_resources=4)

    shill_rows: list[dict] = []
    for n_splits in [0, 2, 3]:
        rev_map = {"VCG": [], "NearestVCG_Core": [], "MRC_Core": [], "LearnedAMA": []}
        drop_map = {"VCG": [], "NearestVCG_Core": [], "MRC_Core": [], "LearnedAMA": []}
        for inst in shill_test:
            clean_v = run_vcg(inst)
            clean_c = run_core_selecting(inst, rule="nearest_vcg")
            clean_m = run_core_selecting(inst, rule="mrc")
            clean_a = run_ama(inst, shill_ama.bidder_weights(inst), shill_ama.unit_reserves, shill_ama.empty_boost)
            w_clean = max(1.0, clean_v.welfare)

            if n_splits == 0:
                atk = inst
            else:
                atk, info = apply_shill_bidding_attack(inst, n_shill_splits=n_splits)
                if not info["attacked"]:
                    continue

            o_v = run_vcg(atk)
            o_c = run_core_selecting(atk, rule="nearest_vcg")
            o_m = run_core_selecting(atk, rule="mrc")
            o_a = run_ama(atk, shill_ama.bidder_weights(atk), shill_ama.unit_reserves, shill_ama.empty_boost)

            for name, o_cur, o_cl in [
                ("VCG", o_v, clean_v),
                ("NearestVCG_Core", o_c, clean_c),
                ("MRC_Core", o_m, clean_m),
                ("LearnedAMA", o_a, clean_a),
            ]:
                rev_map[name].append(o_cur.revenue / w_clean * 100.0)
                drop_map[name].append((o_cur.revenue - o_cl.revenue) / max(1.0, o_cl.revenue) * 100.0)

        for name in rev_map:
            sr = summarize_with_ci(rev_map[name])
            sd = summarize_with_ci(drop_map[name])
            shill_rows.append(
                {
                    "shill_splits": n_splits,
                    "mechanism": name,
                    "revenue_pct_clean_welfare": sr["mean"],
                    "revenue_ci_low": sr["ci_low"],
                    "revenue_ci_high": sr["ci_high"],
                    "revenue_delta_vs_clean_pct": sd["mean"],
                }
            )
    pd.DataFrame(shill_rows).to_csv(REPORTS / "stress_shill_bidding.csv", index=False)
    print("[STRESS] Shill-bidding attack done.")

    # 3. OOD Regime Shift & Demand Crash (honest failure mode of learned reserves!)
    gpu_train = generate_dataset("gpu_cluster", n_instances=18, base_seed=10000, n_bidders=10, n_resources=4)
    gpu_val = generate_dataset("gpu_cluster", n_instances=8, base_seed=13000, n_bidders=10, n_resources=4)
    res_hgb = ContextualReserveModel.fit(gpu_train, gpu_val, model_type="hgb")
    ama_gpu = LearnedAMAModel.fit(
        gpu_train, gpu_val, init_reserves=res_hgb.unit_reserves, init_empty_boost=res_hgb.empty_boost, l2_reg=0.25, n_iters=28, seed=42
    )

    ood_scenarios = {
        "in_dist_gpu": generate_dataset("gpu_cluster", n_instances=18, base_seed=16000, n_bidders=10, n_resources=4),
        "demand_crash_0.5x": [
            generate_instance("gpu_cluster", seed=9000 + k * 17, n_bidders=10, n_resources=4, scale_mult=0.50)
            for k in range(18)
        ],
        "demand_surge_1.8x": [
            generate_instance("gpu_cluster", seed=9300 + k * 17, n_bidders=10, n_resources=4, scale_mult=1.80)
            for k in range(18)
        ],
        "ood_shock_2x_var": generate_dataset("ood_shock", n_instances=18, base_seed=9600, n_bidders=10, n_resources=4),
        "shift_to_substitutes": generate_dataset("substitutes", n_instances=18, base_seed=9900, n_bidders=10, n_resources=4),
        "shift_to_complementarity": generate_dataset("complementarity", n_instances=18, base_seed=10200, n_bidders=10, n_resources=4),
    }

    ood_rows: list[dict] = []
    for sname, insts in ood_scenarios.items():
        for mname, fn in [
            ("VCG", lambda ins: run_vcg(ins)),
            ("NearestVCG_Core", lambda ins: run_core_selecting(ins, rule="nearest_vcg")),
            ("VCG_Reserve_HGB", lambda ins: run_vcg_reserve(ins, res_hgb.unit_reserves, res_hgb.empty_boost)),
            ("LearnedAMA", lambda ins: run_ama(ins, ama_gpu.bidder_weights(ins), ama_gpu.unit_reserves, ama_gpu.empty_boost)),
        ]:
            wel_p, rev_p, zero_t = [], [], []
            for inst in insts:
                w_star = max(1.0, run_vcg(inst).welfare)
                out = fn(inst)
                wel_p.append(out.welfare / w_star * 100.0)
                rev_p.append(out.revenue / w_star * 100.0)
                zero_t.append(1.0 if len(out.winners) == 0 else 0.0)
            sw = summarize_with_ci(wel_p)
            sr = summarize_with_ci(rev_p)
            ood_rows.append(
                {
                    "scenario": sname,
                    "mechanism": mname,
                    "welfare_pct_mean": sw["mean"],
                    "welfare_pct_ci_low": sw["ci_low"],
                    "welfare_pct_ci_high": sw["ci_high"],
                    "revenue_pct_mean": sr["mean"],
                    "revenue_pct_ci_low": sr["ci_low"],
                    "revenue_pct_ci_high": sr["ci_high"],
                    "zero_trade_pct": float(np.mean(zero_t) * 100.0),
                }
            )
    pd.DataFrame(ood_rows).to_csv(REPORTS / "stress_ood_shift.csv", index=False)
    print("[STRESS] OOD demand shift done.")

    # 4. Ablation Summary: (a) Core rules, (b) AMA component & regularization ablation
    abl_rows: list[dict] = []
    comp_test = generate_dataset("complementarity", n_instances=20, base_seed=36000, n_bidders=10, n_resources=4)
    for rule in ["mrc", "nearest_vcg", "nearest_zero", "nearest_mid"]:
        revs, cuts, ginis, regs, pstds = [], [], [], [], []
        for idx, inst in enumerate(comp_test):
            w_star = max(1.0, run_vcg(inst).welfare)
            out = run_core_selecting(inst, rule=rule)
            revs.append(out.revenue / w_star * 100.0)
            cuts.append(float(out.n_core_cuts))
            ginis.append(compute_fairness_metrics(inst, out)["winner_payoff_gini"])
            pstds.append(float(np.std(out.payments)) if len(out.payments) > 1 else 0.0)
            if idx < 8:
                regs.append(
                    audit_strategic_regret(
                        inst,
                        lambda ins, rv, r=rule: run_core_selecting(ins, reported_values=rv, rule=r),
                        opt_welfare=w_star,
                    )["total_regret_pct_welfare"]
                )
        sr = summarize_with_ci(revs)
        abl_rows.append(
            {
                "ablation_group": "core_rule",
                "variant": rule,
                "metric_primary_name": "revenue_pct_welfare",
                "metric_primary_mean": sr["mean"],
                "metric_primary_ci_low": sr["ci_low"],
                "metric_primary_ci_high": sr["ci_high"],
                "welfare_pct_mean": 100.0,
                "secondary_metric_1": float(np.mean(regs)),  # regret %
                "secondary_metric_2": float(np.mean(ginis)), # payoff gini
                "secondary_metric_3": float(np.mean(cuts)),  # core cuts
                "secondary_metric_4": float(np.mean(pstds)), # payment std
            }
        )

    gpu_test = generate_dataset("gpu_cluster", n_instances=20, base_seed=16000, n_bidders=10, n_resources=4)
    small_train = gpu_train[:6]
    small_val = gpu_val[:4]
    ama_configs = [
        ("VCG_baseline", None),
        ("AMA_WeightsOnly", (gpu_train, gpu_val, 15.0, True, False)),
        ("AMA_ReservesOnly", (gpu_train, gpu_val, 15.0, False, True)),
        ("AMA_Full_Unreg_N6", (small_train, small_val, 0.0, True, True)),
        ("AMA_Full_Reg_N6", (small_train, small_val, 60.0, True, True)),
        ("AMA_Full_Unreg_N18", (gpu_train, gpu_val, 0.0, True, True)),
        ("AMA_Full_Reg_N18", (gpu_train, gpu_val, 35.0, True, True)),
        ("AMA_Full_HighReg_N18", (gpu_train, gpu_val, 250.0, True, True)),
    ]
    for vname, cfg in ama_configs:
        if cfg is None:
            revs, wels, ginis, swrs = [], [], [], []
            for inst in gpu_test:
                out = run_vcg(inst)
                w_star = max(1.0, out.welfare)
                revs.append(out.revenue / w_star * 100.0)
                wels.append(100.0)
                fm = compute_fairness_metrics(inst, out)
                ginis.append(fm["winner_payoff_gini"])
                swrs.append(fm["small_win_rate"] * 100.0)
            tr_rev = float("nan")
            th_norm = 0.0
        else:
            tr, va, l2, uw, ur = cfg
            m = LearnedAMAModel.fit(
                tr, va, init_reserves=res_hgb.unit_reserves if ur else None,
                init_empty_boost=res_hgb.empty_boost if ur else 0.0,
                l2_reg=l2, n_iters=24, seed=42, use_weights=uw, use_reserves=ur,
            )
            revs, wels, ginis, swrs = [], [], [], []
            for inst in gpu_test:
                w_star = max(1.0, run_vcg(inst).welfare)
                out = run_ama(inst, m.bidder_weights(inst), m.unit_reserves, m.empty_boost)
                revs.append(out.revenue / w_star * 100.0)
                wels.append(out.welfare / w_star * 100.0)
                fm = compute_fairness_metrics(inst, out)
                ginis.append(fm["winner_payoff_gini"])
                swrs.append(fm["small_win_rate"] * 100.0)
            tr_rev = m.train_revenue
            th_norm = float(np.linalg.norm(m.theta))
        sr = summarize_with_ci(revs)
        abl_rows.append(
            {
                "ablation_group": "ama_ablation",
                "variant": vname,
                "metric_primary_name": "revenue_pct_welfare",
                "metric_primary_mean": sr["mean"],
                "metric_primary_ci_low": sr["ci_low"],
                "metric_primary_ci_high": sr["ci_high"],
                "welfare_pct_mean": float(np.mean(wels)),
                "secondary_metric_1": float(np.mean(swrs)),  # small bidder win rate %
                "secondary_metric_2": float(np.mean(ginis)), # payoff gini
                "secondary_metric_3": th_norm,               # theta L2 norm
                "secondary_metric_4": tr_rev,                # train rev
            }
        )
    pd.DataFrame(abl_rows).to_csv(REPORTS / "ablation_summary.csv", index=False)

    payload = {
        "complementarity": comp_rows,
        "shill_bidding": shill_rows,
        "ood_shift": ood_rows,
        "ablations": abl_rows,
    }
    (REPORTS / "stress_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[STRESS] All ablations & stress tests saved.")
    return payload


if __name__ == "__main__":
    run_stress_tests()
