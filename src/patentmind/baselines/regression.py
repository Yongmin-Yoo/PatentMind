"""Regression-based fixed-weighting baselines from Section 5.4 (Table 5).

Evaluates 6 supervised regressors over MARG aspect scores (S_T, S_D, S_C) using
K-fold cross-validation, alongside PatentMind's training-free dynamic weighting.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, Lasso, LinearRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from patentmind.metrics import compute_similarity_metrics
from patentmind.schemas import MARGResult


def _extract_matrix(
    records: Sequence[MARGResult | dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: list[list[float]] = []
    ys: list[float] = []
    pm_preds: list[float] = []

    for rec in records:
        if isinstance(rec, MARGResult):
            gt = rec.ground_truth
            if gt is None:
                continue
            xs.append(
                [
                    rec.similarity_technical.score,
                    rec.similarity_domain.score,
                    rec.similarity_claim.score,
                ]
            )
            ys.append(float(gt))
            pm_preds.append(float(rec.final_score))
        else:
            gt = rec.get("ground_truth")
            if gt is None:
                continue
            xs.append(
                [
                    float(rec["similarity_technical"]["score"]),
                    float(rec["similarity_domain"]["score"]),
                    float(rec["similarity_claim"]["score"]),
                ]
            )
            ys.append(float(gt))
            pm_preds.append(float(rec["final_score"]))

    if not xs:
        raise ValueError("No labeled MARG records (ground_truth != None) found for regression evaluation.")
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), np.asarray(pm_preds, dtype=float)


def _build_regressors(seed: int) -> dict[str, Any]:
    return {
        "linear_regression": LinearRegression(),
        "lasso_regression": Lasso(alpha=0.01, random_state=seed),
        "svm": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, epsilon=0.05)),
        "tree_boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=seed
        ),
        "mlp_regressor": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(16, 8),
                activation="relu",
                solver="lbfgs",
                alpha=1e-2,
                max_iter=1000,
                random_state=seed,
            ),
        ),
        "bayesian_ridge": BayesianRidge(),
    }


def evaluate_regression_baselines(
    records: Sequence[MARGResult | dict[str, Any]],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Run K-fold CV across all 6 Table 5 regression baselines plus PatentMind."""
    x_mat, y_vec, pm_preds = _extract_matrix(records)
    n_samples = int(y_vec.size)
    if n_samples < 3:
        raise ValueError(
            f"Regression cross-validation requires at least 3 labeled pairs (got {n_samples})."
        )
    effective_splits = min(n_splits, n_samples)
    kf = KFold(n_splits=effective_splits, shuffle=True, random_state=seed)

    results: dict[str, dict[str, float]] = {}
    for name in _build_regressors(seed):
        oof_preds = np.zeros(n_samples, dtype=float)
        for train_idx, test_idx in kf.split(x_mat):
            model = _build_regressors(seed)[name]
            model.fit(x_mat[train_idx], y_vec[train_idx])
            fold_pred = np.clip(model.predict(x_mat[test_idx]), 0.0, 1.0)
            oof_preds[test_idx] = fold_pred
        results[name] = compute_similarity_metrics(y_vec, oof_preds)

    results["patentmind"] = compute_similarity_metrics(y_vec, pm_preds)
    return results
