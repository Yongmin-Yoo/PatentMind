"""Unit tests for metrics, inter-annotator agreement, I/O loaders, error analysis, and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from patentmind.cli import main as cli_main
from patentmind.io_utils import likert_to_unit, load_patent_pairs
from patentmind.metrics import (
    analyze_errors_by_ipc,
    compute_efficiency_summary,
    compute_similarity_metrics,
    cronbach_alpha,
    extract_top_errors,
    fleiss_kappa,
    summarize_ablations,
)

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_pairs.jsonl"


def test_likert_normalization_matches_table_9() -> None:
    assert likert_to_unit(1.0) == pytest.approx(0.0)
    assert likert_to_unit(2.0) == pytest.approx(0.25)
    assert likert_to_unit(3.0) == pytest.approx(0.50)
    assert likert_to_unit(4.0) == pytest.approx(0.75)
    assert likert_to_unit(5.0) == pytest.approx(1.0)
    assert likert_to_unit(4.3333) == pytest.approx(0.833325, abs=1e-4)


def test_load_jsonl_and_csv(tmp_path: Path) -> None:
    pairs = load_patent_pairs(SAMPLE_PATH)
    assert len(pairs) == 3
    assert pairs[0].ground_truth == pytest.approx(1.0)
    assert pairs[1].ground_truth == pytest.approx(0.5)
    assert pairs[2].ground_truth == pytest.approx(0.0)

    csv_path = tmp_path / "pairs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "patent_a_id",
                "patent_a_title",
                "patent_a_abstract",
                "patent_a_claims",
                "patent_a_ipc_codes",
                "patent_b_id",
                "patent_b_title",
                "patent_b_abstract",
                "patent_b_claims",
                "patent_b_ipc_codes",
                "likert_score",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "pair_id": "csv_001",
                "patent_a_id": "PA1",
                "patent_a_title": "Title A",
                "patent_a_abstract": "Abstract A",
                "patent_a_claims": "1. Claim A",
                "patent_a_ipc_codes": "G06F3/16;H04L29/06",
                "patent_b_id": "PB1",
                "patent_b_title": "Title B",
                "patent_b_abstract": "Abstract B",
                "patent_b_claims": "1. Claim B",
                "patent_b_ipc_codes": "G06F3/16",
                "likert_score": "4",
            }
        )

    csv_pairs = load_patent_pairs(csv_path)
    assert len(csv_pairs) == 1
    assert csv_pairs[0].ground_truth == pytest.approx(0.75)
    assert csv_pairs[0].patent_a.ipc_codes == ["G06F3/16", "H04L29/06"]


def test_agreement_and_similarity_metrics() -> None:
    m = compute_similarity_metrics([0.0, 0.5, 1.0], [0.05, 0.50, 0.95])
    assert m["pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert m["spearman_rho"] == pytest.approx(1.0, abs=1e-6)
    assert m["mae"] == pytest.approx(0.1 / 3.0, abs=1e-6)
    assert m["frac_abs_error_le_0_1"] == pytest.approx(1.0)

    # Perfect inter-annotator agreement across 4 raters
    perfect_ratings = [
        [1, 1, 1, 1],
        [3, 3, 3, 3],
        [5, 5, 5, 5],
        [2, 2, 2, 2],
    ]
    assert fleiss_kappa(perfect_ratings) == pytest.approx(1.0)
    assert cronbach_alpha(perfect_ratings) == pytest.approx(1.0)

    # Moderate disagreement yields strictly intermediate kappa and high alpha
    noisy_ratings = [
        [1, 1, 2, 1],
        [3, 3, 3, 4],
        [5, 4, 5, 5],
        [2, 2, 3, 2],
        [4, 4, 4, 3],
    ]
    kappa = fleiss_kappa(noisy_ratings)
    alpha = cronbach_alpha(noisy_ratings)
    assert 0.3 < kappa < 0.9
    assert 0.9 < alpha < 1.0


def test_ipc_error_analysis_and_ablations() -> None:
    fake_records = [
        {
            "pair_id": "p1",
            "patent_a_id": "A1",
            "patent_b_id": "B1",
            "ipc_codes_a": ["C22B3/00"],
            "ipc_codes_b": ["C22B3/00"],
            "similarity_technical": {"score": 0.60},
            "similarity_domain": {"score": 0.50},
            "similarity_claim": {"score": 0.40},
            "dynamic_weighting": {"dynamic_weights": {"w_technical": 0.5, "w_domain": 0.3, "w_claim": 0.2}},
            "final_score": 0.53,
            "ground_truth": 0.833,
            "api_calls": 14,
            "total_prompt_tokens": 12000,
            "total_completion_tokens": 800,
            "total_tokens": 12800,
            "total_latency_ms": 22000.0,
        },
        {
            "pair_id": "p2",
            "patent_a_id": "A2",
            "patent_b_id": "B2",
            "ipc_codes_a": ["G06K15/02"],
            "ipc_codes_b": ["G06T7/00"],
            "similarity_technical": {"score": 0.55},
            "similarity_domain": {"score": 0.50},
            "similarity_claim": {"score": 0.45},
            "dynamic_weighting": {"dynamic_weights": {"w_technical": 0.4, "w_domain": 0.4, "w_claim": 0.2}},
            "final_score": 0.51,
            "ground_truth": 0.25,
            "api_calls": 14,
            "total_prompt_tokens": 13000,
            "total_completion_tokens": 850,
            "total_tokens": 13850,
            "total_latency_ms": 24000.0,
        },
        {
            "pair_id": "p3",
            "patent_a_id": "A3",
            "patent_b_id": "B3",
            "ipc_codes_a": ["C12N9/12"],
            "ipc_codes_b": ["C12N9/12"],
            "similarity_technical": {"score": 0.90},
            "similarity_domain": {"score": 0.95},
            "similarity_claim": {"score": 0.85},
            "dynamic_weighting": {"dynamic_weights": {"w_technical": 0.4, "w_domain": 0.3, "w_claim": 0.3}},
            "final_score": 0.90,
            "ground_truth": 0.92,
            "api_calls": 14,
            "total_prompt_tokens": 12500,
            "total_completion_tokens": 820,
            "total_tokens": 13320,
            "total_latency_ms": 23000.0,
        },
    ]

    by_ipc = analyze_errors_by_ipc(fake_records, level="subclass")
    assert "C22B" in by_ipc and "G06K" in by_ipc and "C12N" in by_ipc
    top_errs = extract_top_errors(fake_records, top_k=2)
    assert top_errs[0]["pair_id"] == "p1"
    assert top_errs[0]["error_type"] == "Underestimation"
    assert top_errs[1]["error_type"] == "Overestimation"

    eff = compute_efficiency_summary(fake_records)
    assert eff["avg_api_calls"] == pytest.approx(14.0)
    assert eff["estimated_cost_per_pair_usd"] > 0.0

    abl = summarize_ablations(fake_records)
    assert "full" in abl and "equal_weight" in abl and "claim_only" in abl


def test_cli_end_to_end_smoke(tmp_path: Path) -> None:
    pred_path = tmp_path / "marg_preds.jsonl"
    abl_path = tmp_path / "ablations.json"
    reg_path = tmp_path / "regression.json"
    ana_path = tmp_path / "analysis.json"
    cot_path = tmp_path / "cot.jsonl"

    assert cli_main(["demo", "--input", str(SAMPLE_PATH), "--provider", "mock"]) == 0
    assert (
        cli_main(
            [
                "evaluate",
                "--provider",
                "mock",
                "--model",
                "mock-gpt-4o-mini",
                "--input",
                str(SAMPLE_PATH),
                "--output",
                str(pred_path),
                "--quiet",
            ]
        )
        == 0
    )
    assert pred_path.exists()
    assert pred_path.with_suffix(".summary.json").exists()

    assert cli_main(["ablate", "--predictions", str(pred_path), "--output", str(abl_path)]) == 0
    assert "equal_weight" in json.loads(abl_path.read_text(encoding="utf-8"))

    assert (
        cli_main(
            [
                "regress",
                "--predictions",
                str(pred_path),
                "--folds",
                "3",
                "--output",
                str(reg_path),
            ]
        )
        == 0
    )
    assert "mlp_regressor" in json.loads(reg_path.read_text(encoding="utf-8"))

    assert cli_main(["analyze", "--predictions", str(pred_path), "--output", str(ana_path)]) == 0
    assert "top_errors" in json.loads(ana_path.read_text(encoding="utf-8"))

    assert (
        cli_main(
            [
                "baseline",
                "--strategy",
                "cot",
                "--provider",
                "mock",
                "--input",
                str(SAMPLE_PATH),
                "--output",
                str(cot_path),
                "--quiet",
            ]
        )
        == 0
    )
    assert cot_path.exists()
