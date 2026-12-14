"""Unit tests for Section 5 prompting, Word2Vec, and regression weighting baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from patentmind.baselines.embeddings import evaluate_word2vec_baseline
from patentmind.baselines.prompting import VALID_PROMPTING_STRATEGIES, PromptingBaselineRunner
from patentmind.baselines.regression import evaluate_regression_baselines
from patentmind.io_utils import load_patent_pairs
from patentmind.llm_client import MockLLMClient

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_pairs.jsonl"


@pytest.mark.parametrize(
    "strategy,expected_calls",
    [
        ("io", 1),
        ("few_shot", 1),
        ("cot", 1),
        ("cod", 1),
        ("self_consistency", 5),
        ("tot", 4),
    ],
)
def test_prompting_baselines_mock(strategy: str, expected_calls: int) -> None:
    assert strategy in VALID_PROMPTING_STRATEGIES
    pairs = load_patent_pairs(SAMPLE_PATH)
    runner = PromptingBaselineRunner(MockLLMClient(), sc_samples=5, parallel_branches=False)
    preds = runner.evaluate_dataset(pairs, strategy=strategy, show_progress=False)

    assert len(preds) == len(pairs)
    for pred in preds:
        assert 0.0 <= pred.final_score <= 1.0
        assert pred.api_calls == expected_calls
        assert pred.strategy == strategy


def test_word2vec_baseline_smoke() -> None:
    pytest.importorskip("gensim")
    pairs = load_patent_pairs(SAMPLE_PATH)
    preds = evaluate_word2vec_baseline(pairs, vector_size=32, epochs=5, seed=42)
    assert len(preds) == len(pairs)
    for pred in preds:
        assert 0.0 <= pred.final_score <= 1.0


def test_regression_weighting_baselines_kfold() -> None:
    rng = np.random.default_rng(42)
    records = []
    for i in range(25):
        s_t = float(rng.uniform(0.1, 0.95))
        s_d = float(rng.uniform(0.1, 0.95))
        s_c = float(rng.uniform(0.1, 0.95))
        gt = float(np.clip(0.45 * s_t + 0.35 * s_d + 0.20 * s_c + rng.normal(0.0, 0.03), 0.0, 1.0))
        pm = float(np.clip(0.45 * s_t + 0.35 * s_d + 0.20 * s_c, 0.0, 1.0))
        records.append(
            {
                "pair_id": f"syn_{i:02d}",
                "similarity_technical": {"score": s_t},
                "similarity_domain": {"score": s_d},
                "similarity_claim": {"score": s_c},
                "final_score": pm,
                "ground_truth": gt,
            }
        )

    summary = evaluate_regression_baselines(records, n_splits=5, seed=42)
    expected_keys = {
        "linear_regression",
        "lasso_regression",
        "svm",
        "tree_boosting",
        "mlp_regressor",
        "bayesian_ridge",
        "patentmind",
    }
    assert set(summary.keys()) == expected_keys
    for model_name, metrics in summary.items():
        assert metrics["pearson_r"] > 0.70, f"Unexpectedly low correlation for {model_name}"
        assert 0.0 <= metrics["mae"] <= 0.30
