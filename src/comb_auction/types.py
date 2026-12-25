from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class AuctionInstance:
    """Multi-resource combinatorial auction with XOR semantics per bidder."""

    instance_id: str
    regime: str
    n_bidders: int
    n_resources: int
    capacities: np.ndarray        # int64 (R,)
    bidders: np.ndarray           # int32 (M,)
    demands: np.ndarray           # int64 (M, R)
    values: np.ndarray            # float64 (M,) true private values
    bidder_features: np.ndarray   # float64 (N, F) observable pre-auction context
    bidder_tier: np.ndarray       # int32 (N,) 0 = small/startup, 1 = mid, 2 = enterprise
    xor_per_bidder: bool = True
    metadata: dict = field(default_factory=dict)

    @property
    def n_bids(self) -> int:
        return int(self.values.shape[0])

    def with_values(self, new_values: np.ndarray) -> AuctionInstance:
        return AuctionInstance(
            instance_id=self.instance_id,
            regime=self.regime,
            n_bidders=self.n_bidders,
            n_resources=self.n_resources,
            capacities=self.capacities,
            bidders=self.bidders,
            demands=self.demands,
            values=np.asarray(new_values, dtype=np.float64),
            bidder_features=self.bidder_features,
            bidder_tier=self.bidder_tier,
            xor_per_bidder=self.xor_per_bidder,
            metadata=self.metadata,
        )


@dataclass
class WDPResult:
    objective: float
    upper_bound: float
    winners: list[int]
    nodes_explored: int
    pruned_by_bound: int
    pruned_by_conflict: int
    elapsed_us: float
    optimal: bool
    backend: str


@dataclass
class MechanismOutcome:
    mechanism: str
    welfare: float
    revenue: float
    winners: list[int]               # winning bid indices
    winning_bidders: list[int]       # winning bidder IDs (aligned with payments)
    winning_values: list[float]      # TRUE valuations of winners (for IR/welfare)
    reported_values: list[float]     # REPORTED bid values of winners
    payments: list[float]
    capacity_utilization: float
    n_core_cuts: int = 0
    core_max_violation: float = 0.0
    solver_ms: float = 0.0
    optimal: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def winner_utilities(self) -> np.ndarray:
        return np.asarray(self.winning_values, dtype=np.float64) - np.asarray(
            self.payments, dtype=np.float64
        )
