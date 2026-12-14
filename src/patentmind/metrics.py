"""Evaluation metrics, inter-annotator agreement, ablation summary, and error analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

from patentmind.marg import VALID_ABLATIONS, apply_ablation_to_record
from patentmind.schemas import MARGResult


def compute_similarity_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, float]:
    """Compute Pearson r, Spearman rho, MSE, RMSE, MAE, and residual statistics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch between y_true {yt.shape} and y_pred {yp.shape}.")
    n = int(yt.size)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    residuals = yp - yt
    abs_err = np.abs(residuals)
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_err))
    mean_residual = float(np.mean(residuals))
    frac_le_0_1 = float(np.mean(abs_err <= 0.1))

    if n >= 2 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        pr, pp = pearsonr(yt, yp)
        sr, sp = spearmanr(yt, yp)
        pearson_val, pearson_p = float(pr), float(pp)
        spearman_val, spearman_p = float(sr), float(sp)
    else:
        pearson_val = float("nan")
        pearson_p = float("nan")
        spearman_val = float("nan")
        spearman_p = float("nan")

    return {
        "n": float(n),
        "pearson_r": pearson_val,
        "pearson_p": pearson_p,
        "spearman_rho": spearman_val,
        "spearman_p": spearman_p,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mean_residual": mean_residual,
        "frac_abs_error_le_0_1": frac_le_0_1,
    }


def fleiss_kappa(
    ratings: Sequence[Sequence[int]],
    categories: Sequence[int] = (1, 2, 3, 4, 5),
) -> float:
    """Compute Fleiss' Kappa for N items rated by k annotators (Table 1)."""
    mat = np.asarray(ratings, dtype=int)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] < 2:
        raise ValueError("ratings must be a 2D array of shape (n_items, n_raters >= 2).")

    n_items, n_raters = mat.shape
    cat_list = list(categories)
    counts = np.zeros((n_items, len(cat_list)), dtype=float)
    for c_idx, cat in enumerate(cat_list):
        counts[:, c_idx] = np.sum(mat == cat, axis=1)

    p_j = np.sum(counts, axis=0) / (n_items * n_raters)
    p_i = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j ** 2))
    if abs(1.0 - p_e) <= 1e-12:
        return 1.0
    return float((p_bar - p_e) / (1.0 - p_e))


def cronbach_alpha(ratings: Sequence[Sequence[float]]) -> float:
    """Compute Cronbach's Alpha across k raters over N items (Table 1)."""
    mat = np.asarray(ratings, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError("ratings must be a 2D array of shape (n_items >= 2, n_raters >= 2).")
    k = mat.shape[1]
    rater_vars = np.var(mat, axis=0, ddof=1)
    total_scores = np.sum(mat, axis=1)
    total_var = float(np.var(total_scores, ddof=1))
    if total_var <= 1e-12:
        return 1.0
    return float((k / (k - 1.0)) * (1.0 - float(np.sum(rater_vars)) / total_var))


def _record_field(rec: MARGResult | dict[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(rec, MARGResult):
        return getattr(rec, key, default)
    return rec.get(key, default)


def compute_efficiency_summary(
    results: Sequence[MARGResult | dict[str, Any]],
    input_per_1m_usd: float = 0.15,
    output_per_1m_usd: float = 0.60,
) -> dict[str, float]:
    """Aggregate token usage, API call count, latency, and estimated USD cost (Section 5.5)."""
    if not results:
        return {
            "n_pairs": 0.0,
            "avg_api_calls": 0.0,
            "avg_prompt_tokens": 0.0,
            "avg_completion_tokens": 0.0,
            "avg_total_tokens": 0.0,
            "avg_latency_sec": 0.0,
            "estimated_cost_per_pair_usd": 0.0,
            "estimated_total_cost_usd": 0.0,
        }

    calls = [float(_record_field(r, "api_calls", 0)) for r in results]
    p_toks = [float(_record_field(r, "total_prompt_tokens", 0)) for r in results]
    c_toks = [float(_record_field(r, "total_completion_tokens", 0)) for r in results]
    t_toks = [float(_record_field(r, "total_tokens", 0)) for r in results]
    lat_s = [float(_record_field(r, "total_latency_ms", 0.0)) / 1000.0 for r in results]

    avg_p = float(np.mean(p_toks))
    avg_c = float(np.mean(c_toks))
    cost_per_pair = (avg_p / 1_000_000.0) * input_per_1m_usd + (
        avg_c / 1_000_000.0
    ) * output_per_1m_usd

    return {
        "n_pairs": float(len(results)),
        "avg_api_calls": float(np.mean(calls)),
        "avg_prompt_tokens": avg_p,
        "avg_completion_tokens": avg_c,
        "avg_total_tokens": float(np.mean(t_toks)),
        "avg_latency_sec": float(np.mean(lat_s)),
        "estimated_cost_per_pair_usd": cost_per_pair,
        "estimated_total_cost_usd": cost_per_pair * len(results),
    }


def _ipc_bucket(code: str, level: str) -> str:
    clean = code.strip().upper().replace(" ", "")
    if not clean:
        return "UNKNOWN"
    if level == "section":
        return clean[0] if clean[0].isalpha() else "UNKNOWN"
    if level == "subclass":
        return clean[:4] if len(clean) >= 4 else clean
    if level == "full":
        return clean
    raise ValueError(f"Unsupported IPC aggregation level '{level}'. Expected section, subclass, or full.")


def analyze_errors_by_ipc(
    results: Sequence[MARGResult | dict[str, Any]],
    level: str = "subclass",
) -> dict[str, dict[str, float]]:
    """Compute Section 7.2 IPC-level error metrics grouped by primary IPC bucket."""
    grouped: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for rec in results:
        gt = _record_field(rec, "ground_truth")
        if gt is None:
            continue
        pred = float(_record_field(rec, "final_score"))
        ipcs_a = _record_field(rec, "ipc_codes_a", []) or []
        ipcs_b = _record_field(rec, "ipc_codes_b", []) or []
        buckets = {_ipc_bucket(c, level) for c in (list(ipcs_a) + list(ipcs_b))} or {"UNKNOWN"}
        for b in buckets:
            grouped[b][0].append(float(gt))
            grouped[b][1].append(pred)

    summary: dict[str, dict[str, float]] = {}
    for bucket, (yt, yp) in sorted(grouped.items()):
        summary[bucket] = compute_similarity_metrics(yt, yp)
    return summary


def extract_top_errors(
    results: Sequence[MARGResult | dict[str, Any]],
    top_k: int = 50,
) -> list[dict[str, Any]]:
    """Extract the top-K highest absolute error patent pairs (Section 7.3 / Table 9)."""
    scored_rows: list[dict[str, Any]] = []
    for rec in results:
        gt = _record_field(rec, "ground_truth")
        if gt is None:
            continue
        pred = float(_record_field(rec, "final_score"))
        residual = pred - float(gt)
        abs_err = abs(residual)
        err_type = "Underestimation" if residual < 0 else "Overestimation"
        scored_rows.append(
            {
                "pair_id": _record_field(rec, "pair_id"),
                "patent_a_id": _record_field(rec, "patent_a_id"),
                "patent_b_id": _record_field(rec, "patent_b_id"),
                "ipc_codes_a": _record_field(rec, "ipc_codes_a", []),
                "ipc_codes_b": _record_field(rec, "ipc_codes_b", []),
                "ground_truth": float(gt),
                "prediction": pred,
                "residual": residual,
                "abs_error": abs_err,
                "error_type": err_type,
            }
        )
    scored_rows.sort(key=lambda x: x["abs_error"], reverse=True)
    return scored_rows[:top_k]


def summarize_ablations(
    results: Sequence[MARGResult | dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Run all Section 6.1 (Table 7) ablations offline over saved MARG outputs."""
    labeled = [r for r in results if _record_field(r, "ground_truth") is not None]
    if not labeled:
        raise ValueError("No labeled records (ground_truth != None) available for ablation summary.")

    y_true = [float(_record_field(r, "ground_truth")) for r in labeled]
    summary: dict[str, dict[str, float]] = {}

    for variant in VALID_ABLATIONS:
        preds = [apply_ablation_to_record(r, ablation=variant) for r in labeled]
        summary[variant] = compute_similarity_metrics(y_true, preds)

    full_p = summary["full"]["pearson_r"]
    full_s = summary["full"]["spearman_rho"]
    for variant, metrics in summary.items():
        if (
            variant == "full"
            or np.isnan(full_p)
            or np.isnan(full_s)
            or np.isnan(metrics["pearson_r"])
            or np.isnan(metrics["spearman_rho"])
        ):
            metrics["avg_drop_pct"] = 0.0
        else:
            drop_p = (full_p - metrics["pearson_r"]) * 100.0
            drop_s = (full_s - metrics["spearman_rho"]) * 100.0
            metrics["avg_drop_pct"] = 0.5 * (drop_p + drop_s)

    return summary
