from __future__ import annotations

from collections.abc import Callable
import numpy as np

from .mechanisms import find_blocking_coalition
from .types import AuctionInstance, MechanismOutcome


def check_feasibility(instance: AuctionInstance, outcome: MechanismOutcome) -> bool:
    """Verify non-overlapping XOR constraints and multi-resource capacity limits."""
    if not outcome.winners:
        return True
    if len(outcome.winners) != len(set(outcome.winners)):
        return False
    dem = instance.demands[outcome.winners]
    if np.any(np.sum(dem, axis=0) > instance.capacities):
        return False
    if instance.xor_per_bidder:
        bidders = [int(instance.bidders[j]) for j in outcome.winners]
        if len(bidders) != len(set(bidders)):
            return False
    return True


def check_ir(outcome: MechanismOutcome, tol: float = 1e-7) -> tuple[bool, float]:
    """Verify Individual Rationality: 0 <= p_i <= v_i(x*) for every winner."""
    if not outcome.payments:
        return True, 0.0
    p = np.asarray(outcome.payments, dtype=np.float64)
    v = np.asarray(outcome.winning_values, dtype=np.float64)
    min_u = float(np.min(v - p))
    min_p = float(np.min(p))
    ok = (min_u >= -tol) and (min_p >= -tol)
    return ok, min_u


def audit_core_violation(
    instance: AuctionInstance,
    outcome: MechanismOutcome,
    reported_values: np.ndarray | None = None,
) -> float:
    """Return exact maximum blocking coalition violation (<= 0 means in the core)."""
    rv = instance.values if reported_values is None else np.asarray(reported_values, dtype=np.float64)
    sep = find_blocking_coalition(
        instance,
        rv,
        outcome.winning_bidders,
        outcome.reported_values,
        outcome.payments,
    )
    return max(0.0, float(sep["max_violation"]))


def audit_strategic_regret(
    instance: AuctionInstance,
    mechanism_fn: Callable[[AuctionInstance, np.ndarray], MechanismOutcome],
    shading_grid: tuple[float, ...] = (0.0, 0.25, 0.45, 0.60, 0.72, 0.85, 0.95, 1.0, 1.08, 1.20),
    opt_welfare: float | None = None,
) -> dict:
    """Measure unilateral ex-post deviation regret (epsilon-IC) against truthful reporting."""
    base_out = mechanism_fn(instance, instance.values.copy())
    w_denom = opt_welfare if (opt_welfare and opt_welfare > 0) else max(1.0, base_out.welfare)

    # Current truthful utility per bidder
    true_u = np.zeros(instance.n_bidders, dtype=np.float64)
    for b, tv, p in zip(base_out.winning_bidders, base_out.winning_values, base_out.payments):
        true_u[int(b)] = float(tv) - float(p)

    regrets = np.zeros(instance.n_bidders, dtype=np.float64)
    best_alphas = np.ones(instance.n_bidders, dtype=np.float64)
    for i in range(instance.n_bidders):
        mask = instance.bidders == i
        if not np.any(mask):
            continue
        best_u = true_u[i]
        best_a = 1.0
        for alpha in shading_grid:
            if abs(alpha - 1.0) < 1e-12:
                continue
            rep = instance.values.copy()
            rep[mask] = instance.values[mask] * alpha
            dev_out = mechanism_fn(instance, rep)
            u_dev = 0.0
            for b, tv, p in zip(dev_out.winning_bidders, dev_out.winning_values, dev_out.payments):
                if int(b) == i:
                    u_dev = float(tv) - float(p)
                    break
            if u_dev > best_u + 1e-8:
                best_u = u_dev
                best_a = alpha
        regrets[i] = max(0.0, best_u - true_u[i])
        best_alphas[i] = best_a

    return {
        "mean_regret_pct_welfare": float(np.mean(regrets) / w_denom * 100.0),
        "total_regret_pct_welfare": float(np.sum(regrets) / w_denom * 100.0),
        "max_regret_pct_welfare": float(np.max(regrets) / w_denom * 100.0),
        "frac_bidders_gain_from_shading": float(np.mean(regrets > 1e-6)),
        "mean_best_alpha": float(np.mean(best_alphas)),
        "base_revenue": base_out.revenue,
        "base_welfare": base_out.welfare,
    }


def simulate_best_response_equilibrium(
    instance: AuctionInstance,
    mechanism_fn: Callable[[AuctionInstance, np.ndarray], MechanismOutcome],
    n_rounds: int = 4,
    shading_grid: tuple[float, ...] = (0.30, 0.45, 0.60, 0.72, 0.82, 0.90, 0.96, 1.0),
    damping: float = 0.6,
) -> dict:
    """Iterative damped best-response shading dynamics to test revenue erosion under strategic play."""
    alphas = np.ones(instance.n_bidders, dtype=np.float64)
    rev_trace: list[float] = []
    wel_trace: list[float] = []

    for _ in range(n_rounds):
        rep_all = instance.values * alphas[instance.bidders]
        out = mechanism_fn(instance, rep_all)
        rev_trace.append(out.revenue)
        wel_trace.append(out.welfare)

        new_alphas = alphas.copy()
        for i in range(instance.n_bidders):
            mask = instance.bidders == i
            if not np.any(mask):
                continue
            best_u = -1e18
            best_a = alphas[i]
            for cand_a in shading_grid:
                rep_try = rep_all.copy()
                rep_try[mask] = instance.values[mask] * cand_a
                try_out = mechanism_fn(instance, rep_try)
                u_i = 0.0
                for b, tv, p in zip(try_out.winning_bidders, try_out.winning_values, try_out.payments):
                    if int(b) == i:
                        u_i = float(tv) - float(p)
                        break
                if u_i > best_u + 1e-9:
                    best_u = u_i
                    best_a = cand_a
            new_alphas[i] = damping * best_a + (1.0 - damping) * alphas[i]
        alphas = new_alphas

    final_out = mechanism_fn(instance, instance.values * alphas[instance.bidders])
    rev_trace.append(final_out.revenue)
    wel_trace.append(final_out.welfare)
    return {
        "truth_revenue": rev_trace[0],
        "eq_revenue": rev_trace[-1],
        "truth_welfare": wel_trace[0],
        "eq_welfare": wel_trace[-1],
        "mean_alpha": float(np.mean(alphas)),
        "rev_trace": rev_trace,
        "wel_trace": wel_trace,
    }


def apply_shill_bidding_attack(
    instance: AuctionInstance,
    attacker_bidder: int | None = None,
    n_shill_splits: int = 2,
) -> tuple[AuctionInstance, dict]:
    """Split a losing or global bidder's largest bundle into fake identities (Ausubel-Milgrom attack).

    By creating fake identities each bidding on disjoint sub-bundles of a high-value demand,
    an attacker can collapse VCG payments of competing winners (or grab surplus cheaply).
    We select the highest-value multi-resource bid in the instance unless attacker_bidder is set.
    """
    if attacker_bidder is None:
        # Pick highest-value bid with >= 2 active resources (or largest total units)
        total_units = np.sum(instance.demands, axis=1)
        scores = instance.values * (total_units >= 2)
        if np.max(scores) <= 0:
            scores = instance.values
        target_bid_idx = int(np.argmax(scores))
        attacker_bidder = int(instance.bidders[target_bid_idx])
    else:
        cand = np.flatnonzero(instance.bidders == attacker_bidder)
        if cand.size == 0:
            return instance, {"attacked": False}
        target_bid_idx = int(cand[np.argmax(instance.values[cand])])

    target_d = instance.demands[target_bid_idx]
    target_v = float(instance.values[target_bid_idx])
    if int(np.sum(target_d)) < 2:
        return instance, {"attacked": False}

    # Split target_d across n_shill_splits fake disjoint bundles using unit-by-unit round-robin
    units: list[int] = []
    for r in range(instance.n_resources):
        units.extend([r] * int(target_d[r]))
    splits = [np.zeros(instance.n_resources, dtype=np.int64) for _ in range(n_shill_splits)]
    for pos, r in enumerate(units):
        splits[pos % n_shill_splits][r] += 1
    splits = [s for s in splits if np.sum(s) > 0]
    if len(splits) < 2:
        return instance, {"attacked": False}

    # Shill bids split total value proportionally plus modest false-name premium (10% over-report total)
    # to mimic classic false-name bidding wedge against VCG!
    total_u = float(np.sum(target_d))
    new_bidders = list(instance.bidders.tolist())
    new_demands = [row.copy() for row in instance.demands]
    new_values = list(instance.values.tolist())
    new_feats = list(instance.bidder_features.tolist())
    new_tiers = list(instance.bidder_tier.tolist())

    shill_ids: list[int] = []
    for s_idx, sd in enumerate(splits):
        fake_id = instance.n_bidders + s_idx
        shill_ids.append(fake_id)
        new_bidders.append(fake_id)
        new_demands.append(sd)
        # Disjoint shill bids summing slightly above true target value (1.08x) capture classic VCG collapse
        new_values.append(target_v * (float(np.sum(sd)) / total_u) * 1.08)
        new_feats.append(instance.bidder_features[attacker_bidder].tolist())
        new_tiers.append(int(instance.bidder_tier[attacker_bidder]))

    attacked = AuctionInstance(
        instance_id=f"{instance.instance_id}_shill{len(shill_ids)}",
        regime=instance.regime,
        n_bidders=instance.n_bidders + len(shill_ids),
        n_resources=instance.n_resources,
        capacities=instance.capacities.copy(),
        bidders=np.asarray(new_bidders, dtype=np.int32),
        demands=np.vstack(new_demands).astype(np.int64),
        values=np.asarray(new_values, dtype=np.float64),
        bidder_features=np.asarray(new_feats, dtype=np.float64),
        bidder_tier=np.asarray(new_tiers, dtype=np.int32),
        xor_per_bidder=instance.xor_per_bidder,
        metadata={**instance.metadata, "shill_attacker": attacker_bidder, "shill_ids": shill_ids},
    )
    return attacked, {
        "attacked": True,
        "attacker_bidder": attacker_bidder,
        "shill_ids": shill_ids,
        "n_splits": len(shill_ids),
    }


def compute_fairness_metrics(instance: AuctionInstance, outcome: MechanismOutcome) -> dict:
    """Measure allocative fairness across bidder tiers (small startup vs enterprise) and payoff Gini."""
    n = instance.n_bidders
    utilities = np.zeros(n, dtype=np.float64)
    won = np.zeros(n, dtype=bool)
    for b, tv, p in zip(outcome.winning_bidders, outcome.winning_values, outcome.payments):
        ib = int(b)
        if ib < n:
            utilities[ib] = max(0.0, float(tv) - float(p))
            won[ib] = True

    tier = instance.bidder_tier[:n]
    small_mask = tier == 0
    ent_mask = tier == 2
    small_win_rate = float(np.mean(won[small_mask])) if np.any(small_mask) else 0.0
    ent_win_rate = float(np.mean(won[ent_mask])) if np.any(ent_mask) else 0.0

    # Winner payoff Gini coefficient
    if len(outcome.payments) >= 2:
        u_w = np.sort(np.maximum(0.0, np.asarray(outcome.winning_values) - np.asarray(outcome.payments)))
        tot = float(np.sum(u_w))
        if tot > 1e-12:
            idx = np.arange(1, len(u_w) + 1, dtype=np.float64)
            k = float(len(u_w))
            gini = float((2.0 * np.sum(idx * u_w)) / (k * tot) - (k + 1.0) / k)
        else:
            gini = 0.0
    else:
        gini = 0.0

    return {
        "small_win_rate": small_win_rate,
        "enterprise_win_rate": ent_win_rate,
        "winner_payoff_gini": max(0.0, min(1.0, gini)),
    }
