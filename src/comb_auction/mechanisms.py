from __future__ import annotations

import time
import numpy as np
from scipy.optimize import linprog, minimize

from .types import AuctionInstance, MechanismOutcome
from .wdp import CPP_AVAILABLE, get_cpp_module, solve_wdp, solve_wdp_greedy


def _capacity_utilization(instance: AuctionInstance, winners: list[int]) -> float:
    total_cap = float(np.sum(instance.capacities))
    if total_cap <= 0.0 or not winners:
        return 0.0
    used = float(np.sum(instance.demands[winners]))
    return used / total_cap


def _group_winners(
    instance: AuctionInstance,
    reported_values: np.ndarray,
    winners: list[int],
) -> tuple[list[int], list[float], list[float], float, float]:
    b_to_pos: dict[int, int] = {}
    win_bidders: list[int] = []
    win_true: list[float] = []
    win_rep: list[float] = []
    for idx in winners:
        b = int(instance.bidders[idx])
        tv = float(instance.values[idx])
        rv = float(reported_values[idx])
        if b not in b_to_pos:
            b_to_pos[b] = len(win_bidders)
            win_bidders.append(b)
            win_true.append(tv)
            win_rep.append(rv)
        else:
            p = b_to_pos[b]
            win_true[p] += tv
            win_rep[p] += rv
    return win_bidders, win_true, win_rep, float(sum(win_true)), float(sum(win_rep))


def find_blocking_coalition(
    instance: AuctionInstance,
    reported_values: np.ndarray,
    winner_bidders: list[int],
    winner_reported_values: list[float],
    winner_payments: list[float],
    max_nodes: int = 5_000_000,
) -> dict:
    """Exact single-WDP separation oracle for Day-Raghavan core inequalities."""
    if CPP_AVAILABLE:
        cpp = get_cpp_module()
        return cpp.find_blocking_coalition(
            np.ascontiguousarray(reported_values, dtype=np.float64),
            np.ascontiguousarray(instance.bidders, dtype=np.int32),
            np.ascontiguousarray(instance.demands, dtype=np.int64),
            np.ascontiguousarray(instance.capacities, dtype=np.int64),
            np.ascontiguousarray(winner_bidders, dtype=np.int32),
            np.ascontiguousarray(winner_reported_values, dtype=np.float64),
            np.ascontiguousarray(winner_payments, dtype=np.float64),
            bool(instance.xor_per_bidder),
            int(max_nodes),
        )

    payoff = np.zeros(instance.n_bidders, dtype=np.float64)
    for wb, wv, wp in zip(winner_bidders, winner_reported_values, winner_payments):
        payoff[int(wb)] = float(wv) - float(wp)
    adj_vals = reported_values - payoff[instance.bidders]
    res = solve_wdp(instance, values=adj_vals, backend="highs_milp")
    coal_bidders = sorted({int(instance.bidders[i]) for i in res.winners})
    coal_welfare = float(sum(reported_values[i] for i in res.winners))
    return {
        "max_violation": float(res.objective - sum(winner_payments)),
        "coalition_bidders": coal_bidders,
        "coalition_welfare": coal_welfare,
        "coalition_winners": res.winners,
        "nodes_explored": res.nodes_explored,
        "elapsed_us": res.elapsed_us,
        "optimal": res.optimal,
    }


def run_greedy_ratio(
    instance: AuctionInstance,
    reported_values: np.ndarray | None = None,
    exponent: float = 0.5,
) -> MechanismOutcome:
    """Fast greedy LOS-style heuristic with pay-as-bid payments."""
    rv = instance.values if reported_values is None else np.asarray(reported_values, dtype=np.float64)
    res = solve_wdp_greedy(instance, values=rv, exponent=exponent)
    wb, wt, wr, welfare, rev = _group_winners(instance, rv, res.winners)
    return MechanismOutcome(
        mechanism="GreedyRatio",
        welfare=welfare,
        revenue=rev,
        winners=res.winners,
        winning_bidders=wb,
        winning_values=wt,
        reported_values=wr,
        payments=wr[:],
        capacity_utilization=_capacity_utilization(instance, res.winners),
        solver_ms=res.elapsed_us / 1000.0,
        optimal=False,
    )


def run_first_price(
    instance: AuctionInstance,
    reported_values: np.ndarray | None = None,
    shade_factor: float = 1.0,
    mechanism_name: str | None = None,
) -> MechanismOutcome:
    """Exact-WDP First-Price (Pay-as-Bid) combinatorial auction."""
    rv_raw = instance.values if reported_values is None else np.asarray(reported_values, dtype=np.float64)
    rv = rv_raw * float(shade_factor)
    res = solve_wdp(instance, values=rv)
    wb, wt, wr, welfare, rev = _group_winners(instance, rv, res.winners)
    name = mechanism_name or ("FirstPrice_Truth" if abs(shade_factor - 1.0) < 1e-12 else "FirstPrice_Shaded")
    return MechanismOutcome(
        mechanism=name,
        welfare=welfare,
        revenue=rev,
        winners=res.winners,
        winning_bidders=wb,
        winning_values=wt,
        reported_values=wr,
        payments=wr[:],
        capacity_utilization=_capacity_utilization(instance, res.winners),
        solver_ms=res.elapsed_us / 1000.0,
        optimal=res.optimal,
        extra={"shade_factor": float(shade_factor)},
    )


def run_vcg(
    instance: AuctionInstance,
    reported_values: np.ndarray | None = None,
    max_nodes: int = 5_000_000,
) -> MechanismOutcome:
    """Exact Vickrey-Clarke-Groves (VCG) mechanism (DSIC, IR, Welfare-Maximizing)."""
    rv = instance.values if reported_values is None else np.asarray(reported_values, dtype=np.float64)
    if CPP_AVAILABLE:
        cpp = get_cpp_module()
        raw = cpp.solve_vcg(
            np.ascontiguousarray(rv, dtype=np.float64),
            np.ascontiguousarray(instance.bidders, dtype=np.int32),
            np.ascontiguousarray(instance.demands, dtype=np.int64),
            np.ascontiguousarray(instance.capacities, dtype=np.int64),
            bool(instance.xor_per_bidder),
            int(max_nodes),
            0.0,
        )
        winners = [int(x) for x in raw["winners"]]
        wb, wt, wr, welfare, _ = _group_winners(instance, rv, winners)
        # Align payments strictly with wb order
        p_map = {int(b): float(p) for b, p in zip(raw["winning_bidders"], raw["payments"])}
        payments = [p_map[b] for b in wb]
        return MechanismOutcome(
            mechanism="VCG",
            welfare=welfare,
            revenue=float(sum(payments)),
            winners=winners,
            winning_bidders=wb,
            winning_values=wt,
            reported_values=wr,
            payments=payments,
            capacity_utilization=_capacity_utilization(instance, winners),
            solver_ms=float(raw["elapsed_us"]) / 1000.0,
            optimal=bool(raw["all_optimal"]),
        )

    t0 = time.perf_counter()
    full = solve_wdp(instance, values=rv, backend="highs_milp")
    wb, wt, wr, welfare, _ = _group_winners(instance, rv, full.winners)
    payments: list[float] = []
    all_opt = full.optimal
    for b, w_rep in zip(wb, wr):
        loo = solve_wdp(instance, values=rv, backend="highs_milp", excluded_bidder=b)
        all_opt = all_opt and loo.optimal
        p = max(0.0, min(w_rep, loo.objective - (full.objective - w_rep)))
        payments.append(p)
    return MechanismOutcome(
        mechanism="VCG",
        welfare=welfare,
        revenue=float(sum(payments)),
        winners=full.winners,
        winning_bidders=wb,
        winning_values=wt,
        reported_values=wr,
        payments=payments,
        capacity_utilization=_capacity_utilization(instance, full.winners),
        solver_ms=(time.perf_counter() - t0) * 1000.0,
        optimal=all_opt,
    )


def run_ama(
    instance: AuctionInstance,
    bidder_weights: np.ndarray,
    unit_reserves: np.ndarray,
    empty_boost: float = 0.0,
    reported_values: np.ndarray | None = None,
    mechanism_name: str = "LearnedAMA",
    max_nodes: int = 5_000_000,
) -> MechanismOutcome:
    """Exact Roberts (1979) Affine Maximizer Auction: DSIC & IR with exact reserve floor."""
    rv = instance.values if reported_values is None else np.asarray(reported_values, dtype=np.float64)
    w = np.asarray(bidder_weights, dtype=np.float64)
    tau = np.asarray(unit_reserves, dtype=np.float64)
    if np.any(w <= 0.0):
        raise ValueError("All AMA bidder_weights must be strictly positive for DSIC/IR.")
    if np.any(tau < 0.0) or empty_boost < 0.0:
        raise ValueError("AMA unit_reserves and empty_boost must be non-negative.")

    if CPP_AVAILABLE:
        cpp = get_cpp_module()
        raw = cpp.solve_ama(
            np.ascontiguousarray(rv, dtype=np.float64),
            np.ascontiguousarray(instance.bidders, dtype=np.int32),
            np.ascontiguousarray(instance.demands, dtype=np.int64),
            np.ascontiguousarray(instance.capacities, dtype=np.int64),
            np.ascontiguousarray(w, dtype=np.float64),
            np.ascontiguousarray(tau, dtype=np.float64),
            float(empty_boost),
            bool(instance.xor_per_bidder),
            int(max_nodes),
            0.0,
        )
        winners = [int(x) for x in raw["winners"]]
        wb, wt, wr, welfare, _ = _group_winners(instance, rv, winners)
        p_map = {int(b): float(p) for b, p in zip(raw["winning_bidders"], raw["payments"])}
        payments = [p_map[b] for b in wb]
        return MechanismOutcome(
            mechanism=mechanism_name,
            welfare=welfare,
            revenue=float(sum(payments)),
            winners=winners,
            winning_bidders=wb,
            winning_values=wt,
            reported_values=wr,
            payments=payments,
            capacity_utilization=_capacity_utilization(instance, winners),
            solver_ms=float(raw["elapsed_us"]) / 1000.0,
            optimal=bool(raw["all_optimal"]),
            extra={"empty_boost": float(empty_boost)},
        )

    t0 = time.perf_counter()
    reserve_cost = instance.demands @ tau
    eff = w[instance.bidders] * rv - reserve_cost
    full = solve_wdp(instance, values=eff, backend="highs_milp")
    if full.objective <= empty_boost + 1e-9 or not full.winners:
        return MechanismOutcome(
            mechanism=mechanism_name,
            welfare=0.0,
            revenue=0.0,
            winners=[],
            winning_bidders=[],
            winning_values=[],
            reported_values=[],
            payments=[],
            capacity_utilization=0.0,
            solver_ms=(time.perf_counter() - t0) * 1000.0,
            optimal=full.optimal,
        )
    wb, wt, wr, welfare, _ = _group_winners(instance, rv, full.winners)
    payments = []
    all_opt = full.optimal
    for b, w_rep in zip(wb, wr):
        loo = solve_wdp(instance, values=eff, backend="highs_milp", excluded_bidder=b)
        all_opt = all_opt and loo.optimal
        alt = max(empty_boost, loo.objective)
        p = max(0.0, min(w_rep, w_rep - (full.objective - alt) / w[b]))
        payments.append(p)
    return MechanismOutcome(
        mechanism=mechanism_name,
        welfare=welfare,
        revenue=float(sum(payments)),
        winners=full.winners,
        winning_bidders=wb,
        winning_values=wt,
        reported_values=wr,
        payments=payments,
        capacity_utilization=_capacity_utilization(instance, full.winners),
        solver_ms=(time.perf_counter() - t0) * 1000.0,
        optimal=all_opt,
    )


def run_vcg_reserve(
    instance: AuctionInstance,
    unit_reserves: np.ndarray,
    empty_boost: float = 0.0,
    reported_values: np.ndarray | None = None,
    mechanism_name: str = "VCG_Reserve",
) -> MechanismOutcome:
    """VCG with observable-feature reserve prices (unit weights w_i=1, exact DSIC & IR)."""
    w = np.ones(instance.n_bidders, dtype=np.float64)
    return run_ama(
        instance,
        bidder_weights=w,
        unit_reserves=unit_reserves,
        empty_boost=empty_boost,
        reported_values=reported_values,
        mechanism_name=mechanism_name,
    )


def _solve_core_lp(
    p_vcg: np.ndarray,
    v_win: np.ndarray,
    cut_rows: list[np.ndarray],
    cut_rhs: list[float],
) -> tuple[np.ndarray, float]:
    k = len(p_vcg)
    c = np.ones(k, dtype=np.float64)
    bounds = [(float(p_vcg[i]), float(v_win[i])) for i in range(k)]
    if cut_rows:
        A_ub = -np.vstack(cut_rows)
        b_ub = -np.asarray(cut_rhs, dtype=np.float64)
    else:
        A_ub = None
        b_ub = None
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        # Fallback to truthful valuation vector (always trivially in core)
        return v_win.copy(), float(np.sum(v_win))
    p = np.clip(res.x, p_vcg, v_win)
    return p, float(np.sum(p))


def _solve_core_qp(
    target: np.ndarray,
    p_vcg: np.ndarray,
    v_win: np.ndarray,
    r_min: float,
    cut_rows: list[np.ndarray],
    cut_rhs: list[float],
    x0: np.ndarray,
) -> np.ndarray:
    k = len(p_vcg)
    bounds = [(float(p_vcg[i]), float(v_win[i])) for i in range(k)]

    def obj_and_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
        diff = p - target
        return 0.5 * float(np.dot(diff, diff)), diff

    constraints = [
        {
            "type": "ineq",
            "fun": lambda p, rm=r_min: (rm + 1e-5) - float(np.sum(p)),
            "jac": lambda _p: -np.ones(k, dtype=np.float64),
        }
    ]
    if cut_rows:
        A_mat = np.vstack(cut_rows)
        b_vec = np.asarray(cut_rhs, dtype=np.float64)
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda p, A=A_mat, b=b_vec: A @ p - b,
                "jac": lambda _p, A=A_mat: A,
            }
        )

    res = minimize(
        obj_and_grad,
        x0=np.clip(x0, p_vcg, v_win),
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-11, "maxiter": 250},
    )
    if res.x is None or not np.all(np.isfinite(res.x)):
        return x0.copy()
    p = np.clip(res.x, p_vcg, v_win)
    # Verify feasibility against cuts and budget; fall back to x0 if SLSQP drifted
    if np.sum(p) > r_min + 1e-3:
        return x0.copy()
    if cut_rows:
        A_mat = np.vstack(cut_rows)
        b_vec = np.asarray(cut_rhs, dtype=np.float64)
        if np.min(A_mat @ p - b_vec) < -1e-4:
            return x0.copy()
    return p


def run_core_selecting(
    instance: AuctionInstance,
    reported_values: np.ndarray | None = None,
    rule: str = "nearest_vcg",
    max_cuts: int = 200,
    tol: float = 1e-6,
) -> MechanismOutcome:
    """Exact Core-Selecting Combinatorial Auction via Day-Raghavan cutting planes.

    Rules:
        - 'mrc': Minimum-Revenue Core (LP extreme point).
        - 'nearest_vcg': Day & Cramton (2012) L2-Nearest-VCG point on the MRC face.
        - 'nearest_zero': L2-minimum-norm (equalizing) point on the MRC face.
        - 'nearest_mid': L2-nearest to 0.5*(VCG + v) on the MRC face.
    """
    t0 = time.perf_counter()
    rv = instance.values if reported_values is None else np.asarray(reported_values, dtype=np.float64)
    vcg_out = run_vcg(instance, reported_values=rv)
    wb = vcg_out.winning_bidders
    wt = vcg_out.winning_values
    wr = vcg_out.reported_values
    k = len(wb)

    names = {
        "mrc": "MRC_Core",
        "nearest_vcg": "NearestVCG_Core",
        "nearest_zero": "NearestZero_Core",
        "nearest_mid": "NearestMid_Core",
    }
    mech_name = names.get(rule, f"Core_{rule}")

    if k == 0:
        return MechanismOutcome(
            mechanism=mech_name,
            welfare=0.0,
            revenue=0.0,
            winners=[],
            winning_bidders=[],
            winning_values=[],
            reported_values=[],
            payments=[],
            capacity_utilization=0.0,
            solver_ms=(time.perf_counter() - t0) * 1000.0,
            optimal=vcg_out.optimal,
        )

    p_vcg = np.asarray(vcg_out.payments, dtype=np.float64)
    v_win = np.asarray(wr, dtype=np.float64)
    wb_to_pos = {b: idx for idx, b in enumerate(wb)}

    cut_rows: list[np.ndarray] = []
    cut_rhs: list[float] = []
    seen_coalitions: set[tuple[int, ...]] = set()
    n_cuts = 0
    max_viol = 0.0
    p_lp = p_vcg.copy()
    r_min = float(np.sum(p_lp))

    # Phase 1: Converge exact Minimum-Revenue Core LP using C++17 WDP separation oracle
    for _ in range(max_cuts):
        p_lp, r_min = _solve_core_lp(p_vcg, v_win, cut_rows, cut_rhs)
        sep = find_blocking_coalition(instance, rv, wb, wr, p_lp.tolist())
        max_viol = float(sep["max_violation"])
        if max_viol <= tol:
            break
        coal = tuple(int(x) for x in sep["coalition_bidders"])
        if coal in seen_coalitions:
            break
        seen_coalitions.add(coal)
        coal_set = set(coal)
        row = np.array([0.0 if b in coal_set else 1.0 for b in wb], dtype=np.float64)
        rhs = float(sep["coalition_welfare"]) - sum(
            v_win[wb_to_pos[b]] for b in coal_set if b in wb_to_pos
        )
        cut_rows.append(row)
        cut_rhs.append(rhs)
        n_cuts += 1

    if rule == "mrc":
        p_final = p_lp
    else:
        if rule == "nearest_vcg":
            target = p_vcg
        elif rule == "nearest_zero":
            target = np.zeros_like(p_vcg)
        elif rule == "nearest_mid":
            target = 0.5 * (p_vcg + v_win)
        else:
            raise ValueError(f"Unknown core rule: {rule}")

        p_final = p_lp.copy()
        # Phase 2: Project target onto MRC face, certifying zero blocking coalitions!
        for _ in range(max_cuts):
            p_cand = _solve_core_qp(target, p_vcg, v_win, r_min, cut_rows, cut_rhs, p_lp)
            sep = find_blocking_coalition(instance, rv, wb, wr, p_cand.tolist())
            max_viol = float(sep["max_violation"])
            if max_viol <= tol:
                p_final = p_cand
                break
            coal = tuple(int(x) for x in sep["coalition_bidders"])
            if coal in seen_coalitions:
                p_final = p_cand
                break
            seen_coalitions.add(coal)
            coal_set = set(coal)
            row = np.array([0.0 if b in coal_set else 1.0 for b in wb], dtype=np.float64)
            rhs = float(sep["coalition_welfare"]) - sum(
                v_win[wb_to_pos[b]] for b in coal_set if b in wb_to_pos
            )
            cut_rows.append(row)
            cut_rhs.append(rhs)
            n_cuts += 1
            p_lp, r_min = _solve_core_lp(p_vcg, v_win, cut_rows, cut_rhs)
            p_final = p_lp

    # Final exact certification check
    final_sep = find_blocking_coalition(instance, rv, wb, wr, p_final.tolist())
    max_viol = max(0.0, float(final_sep["max_violation"]))

    return MechanismOutcome(
        mechanism=mech_name,
        welfare=vcg_out.welfare,
        revenue=float(np.sum(p_final)),
        winners=vcg_out.winners,
        winning_bidders=wb,
        winning_values=wt,
        reported_values=wr,
        payments=[float(x) for x in p_final],
        capacity_utilization=vcg_out.capacity_utilization,
        n_core_cuts=n_cuts,
        core_max_violation=max_viol,
        solver_ms=(time.perf_counter() - t0) * 1000.0,
        optimal=vcg_out.optimal and max_viol <= 1e-4,
        extra={"vcg_revenue": vcg_out.revenue, "r_min_core": r_min},
    )
