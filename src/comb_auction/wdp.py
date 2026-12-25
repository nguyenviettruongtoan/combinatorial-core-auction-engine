from __future__ import annotations

import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .types import AuctionInstance, WDPResult

try:
    from . import _wdp_core as _cpp  # type: ignore[attr-defined]

    CPP_AVAILABLE = True
except ImportError:
    _cpp = None
    CPP_AVAILABLE = False


def get_cpp_module():
    return _cpp


def solve_wdp_cpp(
    instance: AuctionInstance,
    values: np.ndarray | None = None,
    use_ordering: bool = True,
    use_conflict_pruning: bool = True,
    bound_mode: int = 2,
    max_nodes: int = 5_000_000,
    timeout_ms: float = 0.0,
    excluded_bidder: int = -1,
    allowed_bidders: np.ndarray | None = None,
) -> WDPResult:
    if not CPP_AVAILABLE:
        raise RuntimeError("C++17 extension comb_auction._wdp_core is not compiled.")
    vals = np.ascontiguousarray(instance.values if values is None else values, dtype=np.float64)
    bidders = np.ascontiguousarray(instance.bidders, dtype=np.int32)
    demands = np.ascontiguousarray(instance.demands, dtype=np.int64)
    caps = np.ascontiguousarray(instance.capacities, dtype=np.int64)
    allowed_arg = None
    if allowed_bidders is not None:
        allowed_arg = np.ascontiguousarray(allowed_bidders, dtype=bool)
    raw = _cpp.solve_wdp(
        vals,
        bidders,
        demands,
        caps,
        bool(instance.xor_per_bidder),
        bool(use_ordering),
        bool(use_conflict_pruning),
        int(bound_mode),
        int(max_nodes),
        float(timeout_ms),
        int(excluded_bidder),
        allowed_arg,
    )
    return WDPResult(
        objective=float(raw["objective"]),
        upper_bound=float(raw["upper_bound"]),
        winners=[int(x) for x in raw["winners"]],
        nodes_explored=int(raw["nodes_explored"]),
        pruned_by_bound=int(raw["pruned_by_bound"]),
        pruned_by_conflict=int(raw["pruned_by_conflict"]),
        elapsed_us=float(raw["elapsed_us"]),
        optimal=bool(raw["optimal"]),
        backend="cpp17",
    )


def solve_wdp_highs(
    instance: AuctionInstance,
    values: np.ndarray | None = None,
    excluded_bidder: int = -1,
    allowed_bidders: np.ndarray | None = None,
    time_limit_s: float = 10.0,
) -> WDPResult:
    """Exact MILP reference solver via SciPy HiGHS."""
    t0 = time.perf_counter()
    vals = np.asarray(instance.values if values is None else values, dtype=np.float64)
    m = instance.n_bids
    r_cnt = instance.n_resources
    n = instance.n_bidders

    keep = vals > 1e-12
    keep &= np.all(instance.demands >= 0, axis=1)
    keep &= np.all(instance.demands <= instance.capacities[None, :], axis=1)
    if excluded_bidder >= 0:
        keep &= instance.bidders != excluded_bidder
    if allowed_bidders is not None:
        keep &= allowed_bidders[instance.bidders]

    orig_idx = np.flatnonzero(keep)
    mk = int(orig_idx.shape[0])
    if mk == 0:
        return WDPResult(0.0, 0.0, [], 1, 0, 0, (time.perf_counter() - t0) * 1e6, True, "highs_milp")

    v_sub = vals[orig_idx]
    b_sub = instance.bidders[orig_idx]
    d_sub = instance.demands[orig_idx].astype(np.float64)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []

    row_cursor = 0
    for r in range(r_cnt):
        nz = np.flatnonzero(d_sub[:, r] > 0)
        if nz.size > 0:
            rows.extend([row_cursor] * int(nz.size))
            cols.extend(nz.tolist())
            data.extend(d_sub[nz, r].tolist())
            rhs.append(float(instance.capacities[r]))
            row_cursor += 1

    if instance.xor_per_bidder:
        for b in range(n):
            idx = np.flatnonzero(b_sub == b)
            if idx.size > 1:
                rows.extend([row_cursor] * int(idx.size))
                cols.extend(idx.tolist())
                data.extend([1.0] * int(idx.size))
                rhs.append(1.0)
                row_cursor += 1

    if row_cursor == 0:
        winners = orig_idx.tolist()
        obj = float(v_sub.sum())
        return WDPResult(obj, obj, winners, 1, 0, 0, (time.perf_counter() - t0) * 1e6, True, "highs_milp")

    A = csc_matrix((data, (rows, cols)), shape=(row_cursor, mk))
    res = milp(
        c=-v_sub,
        integrality=np.ones(mk, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, -np.inf, np.asarray(rhs, dtype=np.float64)),
        options={"time_limit": time_limit_s, "presolve": True},
    )
    elapsed_us = (time.perf_counter() - t0) * 1e6
    if res.x is None:
        return WDPResult(0.0, float("inf"), [], 0, 0, 0, elapsed_us, False, "highs_milp")

    sel = np.flatnonzero(res.x > 0.5)
    winners = sorted(int(orig_idx[i]) for i in sel)
    obj = float(sum(vals[i] for i in winners))
    return WDPResult(
        objective=obj,
        upper_bound=obj if res.success else float("inf"),
        winners=winners,
        nodes_explored=int(getattr(res, "mip_node_count", 0) or 0),
        pruned_by_bound=0,
        pruned_by_conflict=0,
        elapsed_us=elapsed_us,
        optimal=bool(res.success),
        backend="highs_milp",
    )


def solve_wdp_python_bnb(
    instance: AuctionInstance,
    values: np.ndarray | None = None,
    use_ordering: bool = True,
    bound_mode: int = 1,
    max_nodes: int = 500_000,
    excluded_bidder: int = -1,
) -> WDPResult:
    """Pure-Python Branch-and-Bound baseline for exact benchmarking against C++17."""
    t0 = time.perf_counter()
    vals = np.asarray(instance.values if values is None else values, dtype=np.float64)
    caps = instance.capacities.astype(np.int64)
    inv_caps = np.where(caps > 0, 1.0 / np.maximum(1, caps), 0.0)
    r_cnt = instance.n_resources

    items = []
    for j in range(instance.n_bids):
        b = int(instance.bidders[j])
        if b == excluded_bidder:
            continue
        v = float(vals[j])
        if v <= 1e-12:
            continue
        d = instance.demands[j]
        if np.any(d < 0) or np.any(d > caps):
            continue
        norm_cost = float(np.dot(d, inv_caps))
        ratio = v / max(1e-6, norm_cost)
        items.append((ratio, v, j, b, d.tolist()))

    if use_ordering:
        items.sort(key=lambda t: (-t[0], -t[1], t[2]))

    m = len(items)
    if m == 0:
        return WDPResult(0.0, 0.0, [], 1, 0, 0, (time.perf_counter() - t0) * 1e6, True, "python_bnb")

    rem = caps.tolist()
    used = [False] * instance.n_bidders
    cur_sel: list[int] = []
    best_sel: list[int] = []
    best_val = 0.0
    nodes = 0
    pruned = 0
    aborted = False

    # Warm start greedy
    rem_g = rem[:]
    used_g = used[:]
    val_g = 0.0
    sel_g: list[int] = []
    for idx in range(m):
        _, v, orig_j, b, d = items[idx]
        if instance.xor_per_bidder and used_g[b]:
            continue
        if all(d[r] <= rem_g[r] for r in range(r_cnt)):
            for r in range(r_cnt):
                rem_g[r] -= d[r]
            used_g[b] = True
            val_g += v
            sel_g.append(orig_j)
    best_val = val_g
    best_sel = sel_g

    suffix_sum = [0.0] * (m + 1)
    for idx in range(m - 1, -1, -1):
        suffix_sum[idx] = suffix_sum[idx + 1] + items[idx][1]

    def upper_bound(start: int, cur_val: float) -> float:
        if bound_mode == 0:
            return cur_val + suffix_sum[start]
        bmax: dict[int, float] = {}
        for idx in range(start, m):
            _, v, _, b, d = items[idx]
            if instance.xor_per_bidder and used[b]:
                continue
            if all(d[r] <= rem[r] for r in range(r_cnt)):
                if not instance.xor_per_bidder:
                    bmax[idx] = v
                elif v > bmax.get(b, 0.0):
                    bmax[b] = v
        return cur_val + sum(bmax.values())

    def dfs(start: int, cur_val: float) -> None:
        nonlocal nodes, pruned, best_val, best_sel, aborted
        nodes += 1
        if nodes >= max_nodes:
            aborted = True
            return
        if cur_val > best_val:
            best_val = cur_val
            best_sel = cur_sel[:]
        if start >= m:
            return
        ub = upper_bound(start, cur_val)
        if ub + 1e-8 * (1.0 + max(abs(ub), abs(best_val))) <= best_val:
            pruned += 1
            return
        for idx in range(start, m):
            _, v, orig_j, b, d = items[idx]
            if instance.xor_per_bidder and used[b]:
                continue
            if all(d[r] <= rem[r] for r in range(r_cnt)):
                for r in range(r_cnt):
                    rem[r] -= d[r]
                used[b] = True
                cur_sel.append(orig_j)
                dfs(idx + 1, cur_val + v)
                cur_sel.pop()
                used[b] = False
                for r in range(r_cnt):
                    rem[r] += d[r]
                if aborted:
                    return

    dfs(0, 0.0)
    elapsed_us = (time.perf_counter() - t0) * 1e6
    return WDPResult(
        objective=best_val,
        upper_bound=best_val if not aborted else suffix_sum[0],
        winners=sorted(best_sel),
        nodes_explored=nodes,
        pruned_by_bound=pruned,
        pruned_by_conflict=0,
        elapsed_us=elapsed_us,
        optimal=not aborted,
        backend="python_bnb",
    )


def solve_wdp_greedy(
    instance: AuctionInstance,
    values: np.ndarray | None = None,
    exponent: float = 0.5,
) -> WDPResult:
    """Classic Lehmann-O'Callaghan-Shoham greedy efficiency baseline: v_j / (norm_cost^exponent)."""
    t0 = time.perf_counter()
    vals = np.asarray(instance.values if values is None else values, dtype=np.float64)
    caps = instance.capacities.astype(np.float64)
    inv_caps = np.where(caps > 0, 1.0 / np.maximum(1.0, caps), 0.0)
    norm_cost = np.maximum(1e-6, instance.demands @ inv_caps)
    ratios = vals / (norm_cost ** exponent)
    order = np.argsort(-ratios, kind="mergesort")

    rem = instance.capacities.copy()
    used = np.zeros(instance.n_bidders, dtype=bool)
    winners: list[int] = []
    obj = 0.0
    for j in order:
        v = float(vals[j])
        if v <= 1e-12:
            continue
        b = int(instance.bidders[j])
        if instance.xor_per_bidder and used[b]:
            continue
        d = instance.demands[j]
        if np.all(d <= rem):
            rem -= d
            used[b] = True
            winners.append(int(j))
            obj += v
    elapsed_us = (time.perf_counter() - t0) * 1e6
    return WDPResult(
        objective=obj,
        upper_bound=float("inf"),
        winners=sorted(winners),
        nodes_explored=1,
        pruned_by_bound=0,
        pruned_by_conflict=0,
        elapsed_us=elapsed_us,
        optimal=False,
        backend="greedy_ratio",
    )


def solve_wdp(
    instance: AuctionInstance,
    values: np.ndarray | None = None,
    backend: str = "auto",
    **kwargs,
) -> WDPResult:
    if backend == "auto":
        backend = "cpp17" if CPP_AVAILABLE else "highs_milp"
    if backend == "cpp17":
        return solve_wdp_cpp(instance, values=values, **kwargs)
    if backend == "highs_milp":
        return solve_wdp_highs(instance, values=values, **kwargs)
    if backend == "python_bnb":
        return solve_wdp_python_bnb(instance, values=values, **kwargs)
    if backend == "greedy_ratio":
        return solve_wdp_greedy(instance, values=values, **kwargs)
    raise ValueError(f"Unknown WDP backend: {backend}")
