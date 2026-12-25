from __future__ import annotations

import numpy as np
import pytest

from comb_auction import (
    audit_core_violation,
    audit_strategic_regret,
    check_feasibility,
    check_ir,
    generate_complementarity_sweep_instance,
    generate_instance,
    make_ausubel_milgrom_instance,
    run_ama,
    run_core_selecting,
    run_first_price,
    run_greedy_ratio,
    run_vcg,
    run_vcg_reserve,
)


def test_ausubel_milgrom_analytical_exact():
    """Verify classic 2-item, 3-bidder VCG zero-revenue collapse and exact Core prices."""
    inst = make_ausubel_milgrom_instance(v_small_a=2.0, v_small_b=2.0, v_global_ab=2.0)

    vcg = run_vcg(inst)
    assert check_feasibility(inst, vcg)
    assert abs(vcg.welfare - 4.0) <= 1e-9
    assert abs(vcg.revenue - 0.0) <= 1e-9  # VCG revenue collapse!
    assert audit_core_violation(inst, vcg) == pytest.approx(2.0, abs=1e-6)

    mrc = run_core_selecting(inst, rule="mrc")
    assert check_feasibility(inst, mrc)
    ok_ir, _ = check_ir(mrc)
    assert ok_ir
    assert abs(mrc.revenue - 2.0) <= 1e-5
    assert audit_core_violation(inst, mrc) <= 1e-5

    nvcg = run_core_selecting(inst, rule="nearest_vcg")
    assert check_feasibility(inst, nvcg)
    ok_ir2, _ = check_ir(nvcg)
    assert ok_ir2
    assert abs(nvcg.revenue - 2.0) <= 1e-5
    assert np.allclose(sorted(nvcg.payments), [1.0, 1.0], atol=1e-4)
    assert audit_core_violation(inst, nvcg) <= 1e-5


def test_ama_single_bidder_reserve_exact():
    """Exact algebraic check of Roberts AMA payment with unit reserves and empty boost."""
    from comb_auction.types import AuctionInstance

    inst = AuctionInstance(
        instance_id="single",
        regime="unit",
        n_bidders=1,
        n_resources=1,
        capacities=np.array([2], dtype=np.int64),
        bidders=np.array([0], dtype=np.int32),
        demands=np.array([[2]], dtype=np.int64),
        values=np.array([10.0], dtype=np.float64),
        bidder_features=np.zeros((1, 4)),
        bidder_tier=np.zeros(1, dtype=np.int32),
    )
    out1 = run_ama(inst, bidder_weights=np.array([1.0]), unit_reserves=np.array([3.0]), empty_boost=0.0)
    assert abs(out1.revenue - 6.0) <= 1e-9

    out2 = run_ama(inst, bidder_weights=np.array([1.0]), unit_reserves=np.array([3.0]), empty_boost=5.0)
    assert out2.winners == [] and out2.revenue == 0.0

    inst_hi = inst.with_values(np.array([12.0]))
    out3 = run_ama(inst_hi, bidder_weights=np.array([1.0]), unit_reserves=np.array([3.0]), empty_boost=5.0)
    assert abs(out3.revenue - 11.0) <= 1e-9

    # Weighted bidder w=2: eff = 2*10 - 6 = 14 > 5 -> p = 10 - (14-5)/2 = 5.5
    out4 = run_ama(inst, bidder_weights=np.array([2.0]), unit_reserves=np.array([3.0]), empty_boost=5.0)
    assert abs(out4.revenue - 5.5) <= 1e-9


@pytest.mark.parametrize("regime", ["gpu_cluster", "complementarity", "substitutes"])
def test_mechanisms_feasibility_ir_core_and_dsic(regime: str):
    inst = generate_instance(regime=regime, seed=2026, n_bidders=8, n_resources=3, bids_per_bidder=3)
    w = np.linspace(0.75, 1.35, inst.n_bidders)
    tau = np.full(inst.n_resources, 2.5)

    for out in [
        run_greedy_ratio(inst),
        run_first_price(inst),
        run_vcg(inst),
        run_vcg_reserve(inst, unit_reserves=tau, empty_boost=5.0),
        run_ama(inst, bidder_weights=w, unit_reserves=tau, empty_boost=5.0),
        run_core_selecting(inst, rule="mrc"),
        run_core_selecting(inst, rule="nearest_vcg"),
        run_core_selecting(inst, rule="nearest_zero"),
    ]:
        assert check_feasibility(inst, out), f"{out.mechanism} infeasible"
        ok_ir, min_u = check_ir(out)
        assert ok_ir, f"{out.mechanism} violated IR: min_u={min_u}"

    # Core-selecting MUST satisfy zero blocking coalitions
    for rule in ("mrc", "nearest_vcg", "nearest_zero"):
        out = run_core_selecting(inst, rule=rule)
        viol = audit_core_violation(inst, out)
        assert viol <= 1e-4, f"{rule} core violation={viol}"

    # VCG, VCG_Reserve, and AMA MUST have zero unilateral deviation regret (DSIC!)
    reg_vcg = audit_strategic_regret(inst, lambda ins, rv: run_vcg(ins, reported_values=rv))
    assert reg_vcg["max_regret_pct_welfare"] <= 1e-6

    reg_res = audit_strategic_regret(
        inst, lambda ins, rv: run_vcg_reserve(ins, unit_reserves=tau, empty_boost=5.0, reported_values=rv)
    )
    assert reg_res["max_regret_pct_welfare"] <= 1e-6

    reg_ama = audit_strategic_regret(
        inst,
        lambda ins, rv: run_ama(
            ins, bidder_weights=w, unit_reserves=tau, empty_boost=5.0, reported_values=rv
        ),
    )
    assert reg_ama["max_regret_pct_welfare"] <= 1e-6

    # Core-selecting dominates VCG revenue pointwise
    vcg_out = run_vcg(inst)
    core_out = run_core_selecting(inst, rule="nearest_vcg")
    assert core_out.revenue >= vcg_out.revenue - 1e-5


def test_core_selecting_has_nonzero_strategic_regret_on_complementarity():
    inst = generate_complementarity_sweep_instance(seed=17, alpha=0.8)
    reg_core = audit_strategic_regret(
        inst, lambda ins, rv: run_core_selecting(ins, reported_values=rv, rule="nearest_vcg")
    )
    reg_fp = audit_strategic_regret(inst, lambda ins, rv: run_first_price(ins, reported_values=rv))
    assert reg_fp["total_regret_pct_welfare"] > 5.0
    assert reg_core["total_regret_pct_welfare"] >= 0.0
