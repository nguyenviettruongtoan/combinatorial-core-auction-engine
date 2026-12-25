from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .mechanisms import run_ama
from .types import AuctionInstance


def _build_bid_features(instances: list[AuctionInstance]) -> tuple[np.ndarray, np.ndarray]:
    """Observable bid-level features ONLY (zero target leakage)."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for inst in instances:
        d = inst.demands.astype(np.float64)
        cap = np.maximum(1.0, inst.capacities.astype(np.float64))
        d_norm = d / cap[None, :]
        n_types = np.sum(d > 0, axis=1, keepdims=True).astype(np.float64)
        total_units = np.sum(d, axis=1, keepdims=True)
        bf = inst.bidder_features[inst.bidders]
        x = np.hstack([d, d_norm, n_types, total_units, bf])
        xs.append(x)
        ys.append(inst.values.astype(np.float64))
    return np.vstack(xs), np.concatenate(ys)


@dataclass
class ContextualReserveModel:
    """Out-of-sample contextual Myerson-style unit reserve price model.

    Learns per-resource unit reserves tau_r >= 0 and empty-allocation floor lambda_0 >= 0
    strictly on the training split using Ridge / HistGradientBoosting valuation predictions
    and empirical hazard/virtual-value tuning on held-out internal validation instances.
    """

    model_type: str
    unit_reserves: np.ndarray
    empty_boost: float
    train_r2: float
    val_r2: float
    selected_quantile: float
    val_revenue: float

    @classmethod
    def fit(
        cls,
        train_instances: list[AuctionInstance],
        val_instances: list[AuctionInstance],
        model_type: str = "hgb",
    ) -> ContextualReserveModel:
        X_tr, y_tr = _build_bid_features(train_instances)
        X_va, y_va = _build_bid_features(val_instances)
        y_tr_log = np.log(np.maximum(1.0, y_tr))

        if model_type == "ridge":
            reg = Ridge(alpha=10.0)
        elif model_type == "hgb":
            reg = HistGradientBoostingRegressor(
                max_depth=4, max_iter=120, learning_rate=0.06, random_state=42
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        reg.fit(X_tr, y_tr_log)
        pred_tr = np.exp(reg.predict(X_tr))
        pred_va = np.exp(reg.predict(X_va))

        def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            ss_res = float(np.sum((y_true - y_pred) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            return 1.0 - ss_res / max(1e-12, ss_tot)

        tr_r2 = r2(y_tr, pred_tr)
        va_r2 = r2(y_va, pred_va)

        # Estimate baseline shadow unit price per resource via NNLS-like non-negative Ridge on demand
        r_cnt = train_instances[0].n_resources
        D_tr = X_tr[:, :r_cnt]
        coef_reg = Ridge(alpha=1.0, fit_intercept=False, positive=True)
        coef_reg.fit(D_tr, np.maximum(0.0, pred_tr))
        base_unit = np.maximum(0.0, coef_reg.coef_)

        # Tune Myerson-style multiplier on internal validation set (strictly out-of-sample for test!)
        best_mult = 0.0
        best_boost = 0.0
        best_rev = -1.0
        mean_val = float(np.mean(y_tr))
        for mult in [0.0, 0.25, 0.45, 0.60, 0.72, 0.85, 0.95, 1.10]:
            tau = base_unit * mult
            for boost_frac in [0.0, 0.35]:
                boost = mean_val * boost_frac
                revs = []
                for inst in val_instances:
                    out = run_ama(
                        inst,
                        bidder_weights=np.ones(inst.n_bidders, dtype=np.float64),
                        unit_reserves=tau,
                        empty_boost=boost,
                    )
                    revs.append(out.revenue)
                avg_r = float(np.mean(revs))
                if avg_r > best_rev:
                    best_rev = avg_r
                    best_mult = mult
                    best_boost = boost

        return cls(
            model_type=model_type,
            unit_reserves=base_unit * best_mult,
            empty_boost=best_boost,
            train_r2=tr_r2,
            val_r2=va_r2,
            selected_quantile=best_mult,
            val_revenue=best_rev,
        )


@dataclass
class LearnedAMAModel:
    """L2-regularized Roberts (1979) Affine Maximizer Auction learned strictly on train+val.

    Parameterizes positive bidder weights purely from PRE-AUCTION observable context features:
        w_i = exp(clip(theta^T z_i, -1.5, 1.5))
    and non-negative resource reserves & empty allocation boost:
        tau_r = exp(log_tau_r) or 0
        lambda_0 >= 0
    Conditional on pre-auction features Z, the resulting auction is EXACTLY DSIC and IR!
    """

    theta: np.ndarray          # (F,) feature weight coefficients for w_i = exp(theta^T z_i)
    unit_reserves: np.ndarray  # (R,)
    empty_boost: float
    l2_reg: float
    train_revenue: float
    val_revenue: float
    history: list[dict]

    def bidder_weights(self, instance: AuctionInstance) -> np.ndarray:
        logits = instance.bidder_features @ self.theta
        return np.exp(np.clip(logits, -1.2, 1.2))

    def evaluate_revenue(self, instances: list[AuctionInstance]) -> float:
        revs = [
            run_ama(
                inst,
                bidder_weights=self.bidder_weights(inst),
                unit_reserves=self.unit_reserves,
                empty_boost=self.empty_boost,
            ).revenue
            for inst in instances
        ]
        return float(np.mean(revs))

    @classmethod
    def fit(
        cls,
        train_instances: list[AuctionInstance],
        val_instances: list[AuctionInstance],
        init_reserves: np.ndarray | None = None,
        init_empty_boost: float = 0.0,
        l2_reg: float = 0.25,
        n_iters: int = 36,
        seed: int = 42,
        use_weights: bool = True,
        use_reserves: bool = True,
    ) -> LearnedAMAModel:
        rng = np.random.default_rng(seed)
        f_dim = train_instances[0].bidder_features.shape[1]
        r_dim = train_instances[0].n_resources

        # Initialize reserves from empirical average unit value if not provided
        if init_reserves is None:
            X_tr, y_tr = _build_bid_features(train_instances)
            reg = Ridge(alpha=1.0, fit_intercept=False, positive=True)
            reg.fit(X_tr[:, :r_dim], y_tr)
            base_tau = np.maximum(0.5, reg.coef_ * 0.55)
            mean_v = float(np.mean(y_tr))
        else:
            base_tau = np.maximum(0.0, init_reserves.copy())
            mean_v = float(np.mean([np.mean(inst.values) for inst in train_instances]))

        theta = np.zeros(f_dim, dtype=np.float64)
        tau = base_tau.copy() if use_reserves else np.zeros(r_dim, dtype=np.float64)
        boost = float(init_empty_boost) if use_reserves else 0.0

        def score_params(th: np.ndarray, ta: np.ndarray, bo: float, insts: list[AuctionInstance]) -> float:
            revs = []
            for inst in insts:
                w = np.exp(np.clip(inst.bidder_features @ th, -1.2, 1.2))
                revs.append(run_ama(inst, w, ta, bo).revenue)
            return float(np.mean(revs))

        def objective(th: np.ndarray, ta: np.ndarray, bo: float) -> float:
            avg_r = score_params(th, ta, bo, train_instances)
            penalty = l2_reg * float(np.dot(th, th))
            return avg_r - penalty

        cur_obj = objective(theta, tau, boost)
        best_theta, best_tau, best_boost = theta.copy(), tau.copy(), boost
        best_val_rev = score_params(theta, tau, boost, val_instances)
        history: list[dict] = [
            {
                "iter": 0,
                "train_rev": cur_obj + l2_reg * float(np.dot(theta, theta)),
                "val_rev": best_val_rev,
                "theta_norm": float(np.linalg.norm(theta)),
            }
        ]

        # Stochastic coordinate-plus-SPSA-style pattern search (robust to discontinuous WDP payments!)
        scale_unit = max(1.0, float(np.mean(base_tau)))
        for it in range(1, n_iters + 1):
            step_frac = 0.55 / (1.0 + 0.08 * it)
            cand_theta = theta.copy()
            cand_tau = tau.copy()
            cand_boost = boost

            mode = it % 3
            if mode == 0 and use_weights:
                # Perturb context weight vector theta (inverse-biasing high-budget bidders boosts pivot!)
                delta = rng.normal(0.0, 0.38 * step_frac, size=f_dim)
                cand_theta = np.clip(theta + delta, -1.0, 1.0)
            elif mode == 1 and use_reserves:
                # Perturb resource unit reserves
                delta = rng.normal(0.0, 0.65 * scale_unit * step_frac, size=r_dim)
                cand_tau = np.maximum(0.0, tau + delta)
            elif use_reserves:
                # Joint step: reserve scaling + empty boost + theta direction
                scale_factor = float(np.exp(rng.normal(0.0, 0.32 * step_frac)))
                cand_tau = np.maximum(0.0, tau * scale_factor)
                cand_boost = max(0.0, boost + float(rng.normal(0.0, 0.35 * mean_v * step_frac)))
                if use_weights:
                    cand_theta = np.clip(theta + rng.normal(0.0, 0.25 * step_frac, size=f_dim), -1.0, 1.0)
            elif use_weights:
                cand_theta = np.clip(theta + rng.normal(0.0, 0.38 * step_frac, size=f_dim), -1.0, 1.0)

            cand_obj = objective(cand_theta, cand_tau, cand_boost)
            if cand_obj > cur_obj + 1e-6:
                theta, tau, boost = cand_theta, cand_tau, cand_boost
                cur_obj = cand_obj

            if it % 4 == 0 or it == n_iters:
                val_r = score_params(theta, tau, boost, val_instances)
                tr_r = cur_obj + l2_reg * float(np.dot(theta, theta))
                history.append(
                    {
                        "iter": it,
                        "train_rev": tr_r,
                        "val_rev": val_r,
                        "theta_norm": float(np.linalg.norm(theta)),
                    }
                )
                # Early model selection strictly on internal validation split
                if val_r >= best_val_rev - 1e-9:
                    best_val_rev = val_r
                    best_theta = theta.copy()
                    best_tau = tau.copy()
                    best_boost = boost

        final_tr_rev = score_params(best_theta, best_tau, best_boost, train_instances)
        return cls(
            theta=best_theta,
            unit_reserves=best_tau,
            empty_boost=best_boost,
            l2_reg=l2_reg,
            train_revenue=final_tr_rev,
            val_revenue=best_val_rev,
            history=history,
        )
