"""Unit tests for Appendix C, D, E, and G structured-output parsers."""

from __future__ import annotations

import pytest

from patentmind.parsers import (
    parse_baseline_score,
    parse_cross_validation,
    parse_dimension_relevance,
    parse_domain_relationship,
    parse_final_score,
    parse_info_distribution,
    parse_similarity_output,
    parse_weight_derivation,
)


def test_parse_similarity_canonical_and_markdown() -> None:
    score, reason = parse_similarity_output(
        "Score: 0.72, Reason: Shared nano-scale LED electrode technology."
    )
    assert score == pytest.approx(0.72)
    assert "LED electrode" in reason

    score_md, reason_md = parse_similarity_output(
        "**Score:** [0.45]\n**Reason:** Lamp vs. display applications differ."
    )
    assert score_md == pytest.approx(0.45)
    assert "Lamp vs. display" in reason_md


def test_parse_domain_relationship() -> None:
    cat, exp = parse_domain_relationship(
        "Category: overlapping, Explanation: Both share partial IPC subclasses."
    )
    assert cat == "overlapping"
    assert "partial IPC" in exp

    cat2, _ = parse_domain_relationship(
        "**Category:** [identical]\nExplanation: Same IPC subclass G06N."
    )
    assert cat2 == "identical"


def test_parse_info_distribution() -> None:
    pat, just = parse_info_distribution(
        "Pattern: dimension dominance, Justification: S_T significantly exceeds S_D and S_C."
    )
    assert pat == "dimension dominance"
    assert "S_T" in just

    pat2, _ = parse_info_distribution(
        "Pattern: complementary dimensions, Justification: High technical offset by low claims."
    )
    assert pat2 == "complementary dimensions"


def test_parse_dimension_relevance_normalizes_sum() -> None:
    (rt, rd, rc), exp = parse_dimension_relevance(
        "Scores: [technical features: 0.50, application domains: 0.30, claim scope: 0.20], "
        "Explanation: Technical methods dominate."
    )
    assert (rt, rd, rc) == pytest.approx((0.50, 0.30, 0.20))
    assert "Technical methods" in exp

    # Unnormalized scores should normalize cleanly to sum = 1.0
    (rt2, rd2, rc2), _ = parse_dimension_relevance(
        "Scores: [technical features: 0.40, application domains: 0.40, claim scope: 0.40], "
        "Explanation: Equal."
    )
    assert rt2 + rd2 + rc2 == pytest.approx(1.0)
    assert rt2 == pytest.approx(1.0 / 3.0)


def test_parse_cross_validation() -> None:
    val, just = parse_cross_validation("Metric: 0.88, Justification: Strong alignment.")
    assert val == pytest.approx(0.88)
    assert "Strong alignment" in just


def test_parse_weight_derivation_variants() -> None:
    (wt, wd, wc), just = parse_weight_derivation(
        "Weights: [w_T: 0.45, w_D: 0.30, w_C: 0.25], Justification: Shared technical core."
    )
    assert (wt, wd, wc) == pytest.approx((0.45, 0.30, 0.25))
    assert "Shared technical core" in just

    # Bracketed numeric list fallback (Figure 3 format)
    (wt2, wd2, wc2), _ = parse_weight_derivation("Weights: [0.4, 0.4, 0.2], Justification: Balanced.")
    assert (wt2, wd2, wc2) == pytest.approx((0.4, 0.4, 0.2))


def test_parse_final_score_appendix_e() -> None:
    assert parse_final_score("Patent_Similarity_MAR :[0.534]") == pytest.approx(0.534)
    assert parse_final_score("Patent_Similarity_MAR: 0.812") == pytest.approx(0.812)


def test_parse_baseline_score() -> None:
    score, reason = parse_baseline_score(
        "Reasoning: Step 1 compare mechanisms. Step 2 compare claims.\nScore: 0.65"
    )
    assert score == pytest.approx(0.65)
    assert "Step 1" in reason

    bare_score, _ = parse_baseline_score("0.82")
    assert bare_score == pytest.approx(0.82)

    with pytest.raises(ValueError):
        parse_similarity_output("No numerical value present here.")
