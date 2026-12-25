from __future__ import annotations

import numpy as np

from comb_auction import (
    ContextualReserveModel,
    LearnedAMAModel,
    apply_shill_bidding_attack,
    audit_strategic_regret,
    check_feasibility,
    check_ir,
    compute_fairness_metrics,
    generate_dataset,
    run_ama,
    run_core_selecting,
    run_vcg,
    run_vcg_reserve,
)


def test_contextual_reserve_and_ama_zero_leakage_and_dsic():
    train = generate_dataset("gpu_cluster", n_instances=10, base_seed=1, n_bidders=8, n_resources=3)
    val = generate_dataset("gpu_cluster", n_instances=6, base_seed=1001, n_bidders=8, n_resources=3)
    test = generate_dataset("gpu_cluster", n_instances=4, base_seed=2001, n_bidders=8, n_resources=3)

    res_model = ContextualReserveModel.fit(train, val, model_type="ridge")
    assert np.all(res_model.unit_reserves >= 0.0)
    assert res_model.empty_boost >= 0.0

    ama_model = LearnedAMAModel.fit(
        train,
        val,
        init_reserves=res_model.unit_reserves,
        init_empty_boost=res_model.empty_boost,
        l2_reg=0.25,
        n_iters=12,
        seed=7,
    )
    inst = test[0]
    w = ama_model.bidder_weights(inst)
    assert np.all(w > 0.0)

    out_res = run_vcg_reserve(inst, res_model.unit_reserves, res_model.empty_boost)
    out_ama = run_ama(inst, w, ama_model.unit_reserves, ama_model.empty_boost)
    assert check_feasibility(inst, out_res) and check_ir(out_res)[0]
    assert check_feasibility(inst, out_ama) and check_ir(out_ama)[0]

    # Learned AMA preserves exact truthfulness (DSIC) on unseen test auction
    reg = audit_strategic_regret(
        inst,
        lambda ins, rv: run_ama(ins, w, ama_model.unit_reserves, ama_model.empty_boost, reported_values=rv),
    )
    assert reg["max_regret_pct_welfare"] <= 1e-6


def test_shill_attack_and_fairness_metrics():
    inst = generate_dataset("complementarity", n_instances=1, base_seed=55, n_bidders=8, n_resources=4)[0]
    attacked, info = apply_shill_bidding_attack(inst, n_shill_splits=2)
    assert info["attacked"]
    assert attacked.n_bidders == inst.n_bidders + info["n_splits"]
    assert attacked.n_bids == inst.n_bids + info["n_splits"]

    out_vcg = run_vcg(attacked)
    out_core = run_core_selecting(attacked, rule="nearest_vcg")
    assert check_feasibility(attacked, out_vcg)
    assert check_feasibility(attacked, out_core)
    assert out_core.revenue >= out_vcg.revenue - 1e-5

    fair = compute_fairness_metrics(inst, run_vcg(inst))
    assert 0.0 <= fair["small_win_rate"] <= 1.0
    assert 0.0 <= fair["enterprise_win_rate"] <= 1.0
    assert 0.0 <= fair["winner_payoff_gini"] <= 1.0
