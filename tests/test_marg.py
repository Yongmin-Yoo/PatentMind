"""Unit and integration tests for the PatentMind MARG engine."""

from __future__ import annotations

import pytest

from patentmind.llm_client import LLMConfig, MockLLMClient
from patentmind.marg import (
    VALID_ABLATIONS,
    MARGConfig,
    PatentMindMARG,
    apply_ablation_to_record,
    compute_ablation_score,
)
from patentmind.schemas import PatentDocument, PatentPair


def _make_pair(pair_id: str = "p1", ipc_a: str = "H01L25/075", ipc_b: str = "H01L25/075") -> PatentPair:
    return PatentPair(
        pair_id=pair_id,
        patent_a=PatentDocument(
            patent_id=f"{pair_id}_A",
            title="Nano-scale LED Electrode Architecture for Lamps",
            abstract="An LED electrode using nano-scale conductive pillars for lighting lamps.",
            claims="1. An LED electrode device comprising a substrate and nano-scale conductive pillars.",
            ipc_codes=[ipc_a],
        ),
        patent_b=PatentDocument(
            patent_id=f"{pair_id}_B",
            title="Method of Fabricating Nano-scale LED Electrodes for Displays",
            abstract="A fabrication method for nano-scale conductive LED electrodes in display panels.",
            claims="1. A method of manufacturing an LED electrode comprising depositing nano-scale pillars.",
            ipc_codes=[ipc_b],
        ),
        ground_truth=0.55,
    )


def _scripted_responder(
    s_t: float,
    s_d: float,
    s_c: float,
    r_domain: str,
    d_info: str,
    w_t: float,
    w_d: float,
    w_c: float,
):
    """Return a deterministic mock responder reproducing exact Appendix H traces."""

    def _reply(prompt: str) -> str:
        if prompt.startswith("Summarize the technical features"):
            return "Nano-scale LED electrode methodology."
        if prompt.startswith("Identify the application domains"):
            return "Optoelectronic lighting and display applications."
        if prompt.startswith("Determine the claim scope"):
            return "Product and manufacturing method claim boundaries."
        if prompt.startswith("Given the technical feature summaries"):
            return f"Score: {s_t}, Reason: Technical similarity."
        if prompt.startswith("Given the application domain summaries"):
            return f"Score: {s_d}, Reason: Domain similarity."
        if prompt.startswith("Given the claim scope summaries"):
            return f"Score: {s_c}, Reason: Claim scope similarity."
        if prompt.startswith("Given the IPC codes"):
            return f"Category: {r_domain}, Explanation: IPC assessment."
        if prompt.startswith("Given the similarity scores S_T"):
            return f"Pattern: {d_info}, Justification: Score distribution."
        if prompt.startswith("Given the context of Patent A"):
            return (
                f"Scores: [technical features: {w_t}, application domains: {w_d}, "
                f"claim scope: {w_c}], Explanation: Contextual relevance."
            )
        if prompt.startswith("Given the dimension relevance scores"):
            return "Metric: 0.88, Justification: High consistency."
        if prompt.startswith("Given the domain relationship R_domain"):
            return (
                f"Weights: [w_T: {w_t}, w_D: {w_d}, w_C: {w_c}], "
                "Justification: Derived from MARG signals."
            )
        if "Patent_Similarity_MAR" in prompt:
            val = w_t * s_t + w_d * s_d + w_c * s_c
            return f"Patent_Similarity_MAR :[{val:.3f}]"
        raise AssertionError(f"Unexpected prompt: {prompt[:80]}")

    return _reply


def test_appendix_h_example_1_exact_reproduction() -> None:
    """Verify Appendix H Example 1: 0.45*0.72 + 0.30*0.45 + 0.25*0.30 = 0.534."""
    client = MockLLMClient(
        responder=_scripted_responder(
            s_t=0.72,
            s_d=0.45,
            s_c=0.30,
            r_domain="identical",
            d_info="dimension dominance",
            w_t=0.45,
            w_d=0.30,
            w_c=0.25,
        )
    )
    engine = PatentMindMARG(client, MARGConfig(parallel_steps=True, use_llm_final_score=True))
    res = engine.evaluate_pair(_make_pair("appendix_h_1"))

    assert res.final_score == pytest.approx(0.534, abs=1e-6)
    assert res.llm_final_score == pytest.approx(0.534, abs=1e-6)
    assert res.dynamic_weighting is not None
    assert res.dynamic_weighting.info_distribution.pattern == "dimension dominance"
    assert res.dynamic_weighting.domain_relationship.category == "identical"
    assert res.dynamic_weighting.cross_validation.score == pytest.approx(0.88)
    assert res.api_calls == 15  # 6 extract + 3 sim + 5 dynamic weighting + 1 Appendix E LLM final


def test_appendix_h_example_2_exact_reproduction() -> None:
    """Verify Appendix H Example 2: 0.35*0.55 + 0.40*0.62 + 0.25*0.38 = 0.5355 (~0.536)."""
    client = MockLLMClient(
        responder=_scripted_responder(
            s_t=0.55,
            s_d=0.62,
            s_c=0.38,
            r_domain="overlapping",
            d_info="complementary dimensions",
            w_t=0.35,
            w_d=0.40,
            w_c=0.25,
        )
    )
    engine = PatentMindMARG(client, MARGConfig(parallel_steps=False))
    res = engine.evaluate_pair(_make_pair("appendix_h_2", ipc_a="G06F3/16", ipc_b="H04L29/06"))

    assert res.final_score == pytest.approx(0.5355, abs=1e-6)
    assert res.dynamic_weighting is not None
    assert res.dynamic_weighting.domain_relationship.category == "overlapping"
    assert res.api_calls == 14  # 6 extract + 3 sim + 5 dynamic weighting


def test_parallel_and_sequential_equivalence_and_caching() -> None:
    pair1 = _make_pair("pair_1")
    pair2 = PatentPair(
        pair_id="pair_2",
        patent_a=pair1.patent_a,  # Reused patent should hit feature cache!
        patent_b=PatentDocument(
            patent_id="pair_2_B",
            title="Wireless IoT Sensor Channel Hopping",
            abstract="Low power frequency hopping for wireless sensor nodes.",
            claims="1. A wireless communication protocol.",
            ipc_codes=["H04W72/04"],
        ),
        ground_truth=0.10,
    )

    eng_par = PatentMindMARG(MockLLMClient(), MARGConfig(parallel_steps=True, cache_features=True))
    eng_seq = PatentMindMARG(MockLLMClient(), MARGConfig(parallel_steps=False, cache_features=True))

    r_par_1 = eng_par.evaluate_pair(pair1)
    r_par_2 = eng_par.evaluate_pair(pair2)
    r_seq_1 = eng_seq.evaluate_pair(pair1)

    assert r_par_1.final_score == pytest.approx(r_seq_1.final_score, abs=1e-9)
    assert r_par_1.api_calls == 14
    # Reusing patent_a saves 3 extraction calls on pair2 (14 - 3 = 11)
    assert r_par_2.api_calls == 11


def test_all_ablation_variants() -> None:
    s_t, s_d, s_c = 0.80, 0.50, 0.20
    w_t, w_d, w_c = 0.50, 0.30, 0.20

    assert compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, "full") == pytest.approx(0.59)
    assert compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, "equal_weight") == pytest.approx(0.50)
    assert compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, "wo_claim") == pytest.approx(
        (0.50 * 0.80 + 0.30 * 0.50) / 0.80
    )
    assert compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, "wo_technical") == pytest.approx(
        (0.30 * 0.50 + 0.20 * 0.20) / 0.50
    )
    assert compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, "wo_domain") == pytest.approx(
        (0.50 * 0.80 + 0.20 * 0.20) / 0.70
    )
    assert compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, "technical_only") == pytest.approx(0.80)
    assert compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, "domain_only") == pytest.approx(0.50)
    assert compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, "claim_only") == pytest.approx(0.20)

    # Check offline recomputation from a live MARGResult dict
    engine = PatentMindMARG(MockLLMClient(LLMConfig(provider="mock", model="mock")))
    res = engine.evaluate_pair(_make_pair("abl_test"))
    res_dict = res.to_dict()
    for variant in VALID_ABLATIONS:
        score = apply_ablation_to_record(res_dict, ablation=variant)
        assert 0.0 <= score <= 1.0
