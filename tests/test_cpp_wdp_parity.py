from __future__ import annotations

import numpy as np
import pytest

from comb_auction import (
    CPP_AVAILABLE,
    AuctionInstance,
    generate_complementarity_sweep_instance,
    generate_instance,
    solve_wdp_cpp,
    solve_wdp_greedy,
    solve_wdp_highs,
    solve_wdp_python_bnb,
)


def test_cpp_extension_loaded():
    assert CPP_AVAILABLE, "C++17 extension _wdp_core must be compiled and loaded."


@pytest.mark.parametrize(
    "regime",
    ["gpu_cluster", "substitutes", "complementarity", "paths_bandwidth", "heavy_tail_enterprise"],
)
def test_cpp_matches_highs_exact_across_regimes(regime: str):
    for seed in range(100, 112):
        inst = generate_instance(regime=regime, seed=seed, n_bidders=9, n_resources=4, bids_per_bidder=4)
        ref = solve_wdp_highs(inst)
        got = solve_wdp_cpp(inst)
        assert got.optimal and ref.optimal
        assert abs(got.objective - ref.objective) <= 1e-6 * (1.0 + abs(ref.objective)), (
            f"Mismatch on {regime} seed={seed}: cpp={got.objective} vs highs={ref.objective}"
        )


def test_cpp_ablation_modes_all_exact():
    for seed in range(10, 22):
        inst = generate_instance("gpu_cluster", seed=seed, n_bidders=7, n_resources=3, bids_per_bidder=3)
        ref = solve_wdp_highs(inst)
        for use_ord in (False, True):
            for use_conf in (False, True):
                for bmode in (0, 1, 2):
                    got = solve_wdp_cpp(
                        inst,
                        use_ordering=use_ord,
                        use_conflict_pruning=use_conf,
                        bound_mode=bmode,
                    )
                    assert got.optimal
                    assert abs(got.objective - ref.objective) <= 1e-6 * (1.0 + abs(ref.objective)), (
                        f"ord={use_ord} conf={use_conf} bmode={bmode}: {got.objective} vs {ref.objective}"
                    )


def test_cpp_matches_python_bnb_and_non_xor():
    for seed in range(30, 40):
        inst = generate_instance("substitutes", seed=seed, n_bidders=6, n_resources=3, bids_per_bidder=3)
        py_res = solve_wdp_python_bnb(inst)
        cpp_res = solve_wdp_cpp(inst)
        assert abs(py_res.objective - cpp_res.objective) <= 1e-6

        # Test XOR disabled (arbitrary multi-bid winning)
        inst_noxor = AuctionInstance(
            instance_id=inst.instance_id + "_noxor",
            regime=inst.regime,
            n_bidders=inst.n_bidders,
            n_resources=inst.n_resources,
            capacities=inst.capacities,
            bidders=inst.bidders,
            demands=inst.demands,
            values=inst.values,
            bidder_features=inst.bidder_features,
            bidder_tier=inst.bidder_tier,
            xor_per_bidder=False,
        )
        h_noxor = solve_wdp_highs(inst_noxor)
        c_noxor = solve_wdp_cpp(inst_noxor)
        assert c_noxor.optimal
        assert abs(c_noxor.objective - h_noxor.objective) <= 1e-6 * (1.0 + abs(h_noxor.objective))


def test_zero_demand_and_large_bitset_over_64_bids():
    rng = np.random.default_rng(777)
    # 1) Edge case with zero-demand free bids (tests Sinha-Zoltners base_v handling)
    inst_zero = AuctionInstance(
        instance_id="zero_dem",
        regime="edge",
        n_bidders=5,
        n_resources=3,
        capacities=np.array([2, 2, 2], dtype=np.int64),
        bidders=np.array([0, 0, 1, 1, 2, 3, 4], dtype=np.int32),
        demands=np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 0],
                [2, 2, 0],
                [0, 2, 2],
                [1, 1, 1],
            ],
            dtype=np.int64,
        ),
        values=np.array([5.0, 12.0, 10.0, 4.0, 19.0, 21.0, 18.0], dtype=np.float64),
        bidder_features=np.zeros((5, 4)),
        bidder_tier=np.zeros(5, dtype=np.int32),
    )
    ref = solve_wdp_highs(inst_zero)
    got = solve_wdp_cpp(inst_zero)
    assert abs(got.objective - ref.objective) <= 1e-6

    # 2) Multi-word bitset (>64 bids, exercises word index >= 1)
    inst_big = generate_instance("gpu_cluster", seed=99, n_bidders=18, n_resources=5, bids_per_bidder=5)
    assert inst_big.n_bids > 64
    ref_big = solve_wdp_highs(inst_big)
    got_big = solve_wdp_cpp(inst_big, max_nodes=2_000_000)
    assert got_big.optimal
    assert abs(got_big.objective - ref_big.objective) <= 1e-6 * (1.0 + abs(ref_big.objective))

    # 3) Check node limit gracefully aborts and returns valid feasible incumbent
    lim = solve_wdp_cpp(inst_big, max_nodes=3)
    assert lim.nodes_explored <= 4
    assert lim.objective <= ref_big.objective + 1e-6

    # 4) Greedy never exceeds optimal
    grd = solve_wdp_greedy(inst_big)
    assert grd.objective <= ref_big.objective + 1e-6


def test_allowed_bidders_and_excluded_bidder():
    inst = generate_complementarity_sweep_instance(seed=11, alpha=0.6)
    mask = np.zeros(inst.n_bidders, dtype=bool)
    mask[[0, 2, 5]] = True
    ref = solve_wdp_highs(inst, allowed_bidders=mask)
    got = solve_wdp_cpp(inst, allowed_bidders=mask)
    assert abs(got.objective - ref.objective) <= 1e-6

    ref_ex = solve_wdp_highs(inst, excluded_bidder=0)
    got_ex = solve_wdp_cpp(inst, excluded_bidder=0)
    assert abs(got_ex.objective - ref_ex.objective) <= 1e-6
