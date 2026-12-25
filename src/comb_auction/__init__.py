"""Combinatorial Core-Selecting Auction Engine.

Exact C++17 Branch-and-Bound WDP, Day-Raghavan Core-Selecting constraint generation,
learned Roberts Affine Maximizer Auctions, and strategic regret auditing.
"""

from .auditing import (
    apply_shill_bidding_attack,
    audit_core_violation,
    audit_strategic_regret,
    check_feasibility,
    check_ir,
    compute_fairness_metrics,
    simulate_best_response_equilibrium,
)
from .generators import (
    generate_complementarity_sweep_instance,
    generate_dataset,
    generate_instance,
    make_ausubel_milgrom_instance,
)
from .learning import ContextualReserveModel, LearnedAMAModel
from .mechanisms import (
    find_blocking_coalition,
    run_ama,
    run_core_selecting,
    run_first_price,
    run_greedy_ratio,
    run_vcg,
    run_vcg_reserve,
)
from .types import AuctionInstance, MechanismOutcome, WDPResult
from .wdp import (
    CPP_AVAILABLE,
    solve_wdp,
    solve_wdp_cpp,
    solve_wdp_greedy,
    solve_wdp_highs,
    solve_wdp_python_bnb,
)

__all__ = [
    "CPP_AVAILABLE",
    "AuctionInstance",
    "WDPResult",
    "MechanismOutcome",
    "ContextualReserveModel",
    "LearnedAMAModel",
    "generate_instance",
    "generate_dataset",
    "generate_complementarity_sweep_instance",
    "make_ausubel_milgrom_instance",
    "solve_wdp",
    "solve_wdp_cpp",
    "solve_wdp_highs",
    "solve_wdp_python_bnb",
    "solve_wdp_greedy",
    "find_blocking_coalition",
    "run_greedy_ratio",
    "run_first_price",
    "run_vcg",
    "run_vcg_reserve",
    "run_ama",
    "run_core_selecting",
    "check_feasibility",
    "check_ir",
    "audit_core_violation",
    "audit_strategic_regret",
    "simulate_best_response_equilibrium",
    "apply_shill_bidding_attack",
    "compute_fairness_metrics",
]
