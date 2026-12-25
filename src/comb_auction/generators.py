from __future__ import annotations

import numpy as np
from .types import AuctionInstance


def make_ausubel_milgrom_instance(
    v_small_a: float = 2.0,
    v_small_b: float = 2.0,
    v_global_ab: float = 2.0,
) -> AuctionInstance:
    """Classic 2-item, 3-bidder Ausubel-Milgrom (2006) VCG zero-revenue example."""
    caps = np.array([1, 1], dtype=np.int64)
    bidders = np.array([0, 1, 2], dtype=np.int32)
    demands = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64)
    values = np.array([v_small_a, v_small_b, v_global_ab], dtype=np.float64)
    feats = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    tiers = np.array([0, 0, 2], dtype=np.int32)
    return AuctionInstance(
        instance_id="ausubel_milgrom_classic",
        regime="complementarity_classic",
        n_bidders=3,
        n_resources=2,
        capacities=caps,
        bidders=bidders,
        demands=demands,
        values=values,
        bidder_features=feats,
        bidder_tier=tiers,
        xor_per_bidder=True,
        metadata={"v_small_a": v_small_a, "v_small_b": v_small_b, "v_global_ab": v_global_ab},
    )


def _sample_bidder_context(
    rng: np.random.Generator, n_bidders: int, enterprise_frac: float = 0.28
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observable pre-auction bidder context: (tier, features, latent willingness multiplier)."""
    u = rng.random(n_bidders)
    tier = np.where(u < 0.42, 0, np.where(u < 1.0 - enterprise_frac, 1, 2)).astype(np.int32)
    # Observable features: [is_enterprise, is_mid, log_historical_budget, reliability_score]
    is_ent = (tier == 2).astype(np.float64)
    is_mid = (tier == 1).astype(np.float64)
    budget_signal = np.clip(
        rng.normal(loc=0.45 * is_ent + 0.15 * is_mid - 0.25 * (tier == 0), scale=0.35, size=n_bidders),
        -1.5,
        2.0,
    )
    urgency_signal = rng.uniform(0.0, 1.0, size=n_bidders)
    features = np.column_stack([is_ent, is_mid, budget_signal, urgency_signal])
    # True valuation multiplier correlated with observable tier/budget + unobserved private noise
    w_mult = np.exp(0.42 * is_ent + 0.18 * is_mid + 0.22 * budget_signal + 0.20 * urgency_signal)
    return tier, features, w_mult


def generate_instance(
    regime: str,
    seed: int,
    n_bidders: int = 12,
    n_resources: int = 4,
    bids_per_bidder: int = 4,
    synergy_alpha: float = 0.35,
    scale_mult: float = 1.0,
    instance_id: str | None = None,
) -> AuctionInstance:
    """CATS-inspired multi-resource GPU compute & spectrum combinatorial auction generator.

    Regimes:
        - gpu_cluster: Heterogeneous indivisible GPU slices, HBM RAM, NVLink, CPU nodes.
        - substitutes: Submodular diminishing returns across bundle sizes (competitive core).
        - complementarity: Superadditive synergies & local-vs-global bidder competition
          (triggers Ausubel-Milgrom VCG revenue collapse).
        - paths_bandwidth: Multi-hop contiguous network/spectrum link bundles.
        - heavy_tail_enterprise: Skewed enterprise vs startup Pareto-like valuations.
        - ood_shock: Out-of-distribution demand surge (2x variance, inverted synergy).
    """
    rng = np.random.default_rng(seed)
    iid = instance_id or f"{regime}_s{seed}"

    if regime == "gpu_cluster":
        caps = rng.integers(5, 10, size=n_resources, dtype=np.int64)
        base_prices = rng.uniform(7.0, 15.0, size=n_resources)
        tier, feats, w_mult = _sample_bidder_context(rng, n_bidders)
        alpha = synergy_alpha
        noise_sigma = 0.28
    elif regime == "substitutes":
        caps = rng.integers(5, 9, size=n_resources, dtype=np.int64)
        base_prices = rng.uniform(8.0, 14.0, size=n_resources)
        tier, feats, w_mult = _sample_bidder_context(rng, n_bidders)
        alpha = -0.35  # strong submodularity
        noise_sigma = 0.22
    elif regime == "complementarity":
        # Tight binary/low-capacity resources create fierce local-vs-global complementarity
        caps = np.full(n_resources, 2, dtype=np.int64)
        base_prices = rng.uniform(10.0, 16.0, size=n_resources)
        tier, feats, w_mult = _sample_bidder_context(rng, n_bidders, enterprise_frac=0.33)
        alpha = max(0.55, synergy_alpha)
        noise_sigma = 0.25
    elif regime == "paths_bandwidth":
        caps = rng.integers(3, 6, size=n_resources, dtype=np.int64)
        base_prices = rng.uniform(9.0, 15.0, size=n_resources)
        tier, feats, w_mult = _sample_bidder_context(rng, n_bidders)
        alpha = 0.25
        noise_sigma = 0.25
    elif regime == "heavy_tail_enterprise":
        caps = rng.integers(4, 8, size=n_resources, dtype=np.int64)
        base_prices = rng.uniform(8.0, 13.0, size=n_resources)
        tier, feats, w_mult = _sample_bidder_context(rng, n_bidders, enterprise_frac=0.25)
        alpha = 0.30
        noise_sigma = 0.55
    elif regime == "ood_shock":
        caps = rng.integers(4, 8, size=n_resources, dtype=np.int64)
        base_prices = rng.uniform(12.0, 22.0, size=n_resources) * scale_mult
        tier, feats, w_mult = _sample_bidder_context(rng, n_bidders, enterprise_frac=0.40)
        alpha = -0.25 if synergy_alpha >= 0 else 0.75
        noise_sigma = 0.60
    else:
        raise ValueError(f"Unknown regime: {regime}")

    bidders_list: list[int] = []
    demands_list: list[np.ndarray] = []
    values_list: list[float] = []

    for i in range(n_bidders):
        k_bids = int(rng.integers(max(1, bids_per_bidder - 1), bids_per_bidder + 2))
        seen_bundles: set[tuple[int, ...]] = set()
        for b_idx in range(k_bids):
            if regime == "paths_bandwidth":
                # Contiguous slice of network links
                start = int(rng.integers(0, n_resources))
                length = int(rng.integers(1, n_resources - start + 1))
                d = np.zeros(n_resources, dtype=np.int64)
                unit_bw = int(rng.integers(1, 3))
                d[start : start + length] = np.minimum(unit_bw, caps[start : start + length])
            elif regime == "complementarity":
                # Local bidders bid on subsets; global (enterprise) bidders demand full/large bundles
                if tier[i] == 2:
                    active_mask = rng.random(n_resources) < 0.85
                    if active_mask.sum() < min(2, n_resources):
                        active_mask[: min(2, n_resources)] = True
                    d = active_mask.astype(np.int64) * rng.integers(1, 3, size=n_resources)
                else:
                    n_active = int(rng.integers(1, max(2, n_resources // 2 + 1)))
                    chosen = rng.choice(n_resources, size=n_active, replace=False)
                    d = np.zeros(n_resources, dtype=np.int64)
                    d[chosen] = 1
                d = np.minimum(d, caps)
            else:
                # GPU cluster / substitutes / heavy-tail / OOD
                n_active = int(rng.integers(1, n_resources + 1))
                chosen = rng.choice(n_resources, size=n_active, replace=False)
                d = np.zeros(n_resources, dtype=np.int64)
                for r in chosen:
                    max_q = max(1, int(caps[r] * (0.75 if tier[i] == 2 else 0.50)))
                    d[r] = int(rng.integers(1, min(int(caps[r]), max_q) + 1))

            if d.sum() == 0:
                d[int(rng.integers(0, n_resources))] = 1
            key = tuple(int(x) for x in d)
            if key in seen_bundles and b_idx > 0:
                continue
            seen_bundles.add(key)

            # Linear resource value + synergy/submodularity term
            lin_val = float(np.dot(d, base_prices))
            n_types = int(np.sum(d > 0))
            if n_types >= 2:
                synergy_factor = 1.0 + alpha * ((n_types - 1) / max(1, n_resources - 1))
            else:
                synergy_factor = 1.0

            if regime == "complementarity" and tier[i] == 2 and n_types >= max(2, n_resources - 1):
                synergy_factor *= 1.0 + 0.45 * synergy_alpha

            # Correlated private shock (heavy tail uses lognormal / Student-like mix)
            if regime == "heavy_tail_enterprise":
                eps = float(np.exp(rng.normal(0.0, noise_sigma)))
                if tier[i] == 2 and rng.random() < 0.25:
                    eps *= float(rng.uniform(1.8, 2.8))
            else:
                eps = float(np.exp(rng.normal(0.0, noise_sigma)))

            # Slight per-bid idiosyncratic preference
            val = max(1.0, lin_val * synergy_factor * w_mult[i] * eps * scale_mult)
            bidders_list.append(i)
            demands_list.append(d)
            values_list.append(val)

    return AuctionInstance(
        instance_id=iid,
        regime=regime,
        n_bidders=n_bidders,
        n_resources=n_resources,
        capacities=caps,
        bidders=np.asarray(bidders_list, dtype=np.int32),
        demands=np.vstack(demands_list).astype(np.int64),
        values=np.asarray(values_list, dtype=np.float64),
        bidder_features=feats,
        bidder_tier=tier,
        xor_per_bidder=True,
        metadata={"seed": seed, "synergy_alpha": alpha, "scale_mult": scale_mult},
    )


def generate_complementarity_sweep_instance(
    seed: int,
    alpha: float,
    n_local: int = 2,
    n_global: int = 2,
    n_resources: int = 4,
) -> AuctionInstance:
    """Controlled local-vs-global complementarity sweep (Ausubel-Milgrom generalization).

    Models the classic wedge where disjoint local winners (e.g., left-half & right-half)
    jointly outbid global enterprise bidders (v_L + v_R > v_G), yet each single local
    bidder's marginal contribution drops sharply as v_G approaches v_L + v_R. As alpha
    increases from 0 to 1.2, global synergy closes the gap, driving VCG revenue sharply
    toward zero while Core-Selecting pricing sustains competitive seller revenue.
    """
    rng = np.random.default_rng(seed)
    caps = np.ones(n_resources, dtype=np.int64)
    n_backups = 2
    n_bidders = n_local + n_backups + n_global
    tier = np.array([0] * (n_local + n_backups) + [2] * n_global, dtype=np.int32)
    feats = np.zeros((n_bidders, 4), dtype=np.float64)
    feats[:, 0] = (tier == 2).astype(np.float64)
    feats[:, 2] = rng.normal(0.0, 0.25, size=n_bidders)
    feats[:, 3] = rng.uniform(0.0, 1.0, size=n_bidders)

    bidders_list: list[int] = []
    demands_list: list[np.ndarray] = []
    values_list: list[float] = []

    half = n_resources // 2
    # Two strong disjoint local bidders (left half & right half)
    for i in range(n_local):
        d_main = np.zeros(n_resources, dtype=np.int64)
        if i % 2 == 0:
            d_main[:half] = 1
        else:
            d_main[half:] = 1
        v_local = 22.0 + float(rng.uniform(-1.5, 1.5))
        bidders_list.append(i)
        demands_list.append(d_main)
        values_list.append(v_local)

    # Weak single-item backup bidders (create baseline competitive floor without destroying the wedge)
    for k in range(n_backups):
        idx = n_local + k
        d_sub = np.zeros(n_resources, dtype=np.int64)
        d_sub[k % half if k % 2 == 0 else half + (k % (n_resources - half))] = 1
        bidders_list.append(idx)
        demands_list.append(d_sub)
        values_list.append(6.0 + float(rng.uniform(-1.0, 1.5)))

    # Global bidders whose full-bundle synergy grows with alpha:
    # alpha=0 -> ~20 (below single local 22 -> weak VCG pressure but backup floor),
    # alpha=1.2 -> ~41 (just below v_L + v_R ~44 -> severe Ausubel-Milgrom VCG collapse!)
    for g in range(n_global):
        idx = n_local + n_backups + g
        d_all = np.ones(n_resources, dtype=np.int64)
        v_global = (20.0 + 18.0 * alpha) + float(rng.uniform(-1.8, 1.8))
        bidders_list.append(idx)
        demands_list.append(d_all)
        values_list.append(v_global)

        # Partial bundle stays much lower when complementarity alpha is high
        if n_resources >= 3:
            drop_r = int(rng.integers(0, n_resources))
            d_part = np.ones(n_resources, dtype=np.int64)
            d_part[drop_r] = 0
            bidders_list.append(idx)
            demands_list.append(d_part)
            values_list.append(max(5.0, v_global * (0.65 - 0.25 * min(1.2, alpha))))

    return AuctionInstance(
        instance_id=f"comp_sweep_a{alpha:.2f}_s{seed}",
        regime="complementarity_sweep",
        n_bidders=n_bidders,
        n_resources=n_resources,
        capacities=caps,
        bidders=np.asarray(bidders_list, dtype=np.int32),
        demands=np.vstack(demands_list).astype(np.int64),
        values=np.asarray(values_list, dtype=np.float64),
        bidder_features=feats,
        bidder_tier=tier,
        xor_per_bidder=True,
        metadata={"seed": seed, "alpha": alpha},
    )


def generate_dataset(
    regime: str,
    n_instances: int,
    base_seed: int,
    **kwargs,
) -> list[AuctionInstance]:
    return [
        generate_instance(regime=regime, seed=base_seed + 17 * k, instance_id=f"{regime}_{k:03d}", **kwargs)
        for k in range(n_instances)
    ]
