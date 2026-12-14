"""Verbatim prompts and prompt builders for PatentMind (Appendices B, C, D, E, and G)."""

from __future__ import annotations

from typing import Sequence

from patentmind.schemas import (
    DimensionRelevance,
    DomainRelationship,
    DynamicWeights,
    InfoDistribution,
    PatentDocument,
    PatentPair,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert patent examiner and intellectual property analyst. "
    "Follow the instructions carefully and adhere strictly to the requested output format."
)

# ---------------------------------------------------------------------------
# Appendix B: Prompts for Feature Extraction (Section 3.1)
# ---------------------------------------------------------------------------

PROMPT_EXTRACT_TECHNICAL = (
    "Summarize the technical features of the patent, focusing on methodologies, "
    "algorithms, and innovation points."
)

PROMPT_EXTRACT_DOMAIN = (
    "Identify the application domains of the patent, including industries, "
    "problem areas, and potential applications."
)

PROMPT_EXTRACT_CLAIM = (
    "Determine the claim scope of the patent, summarizing the legal protection "
    "boundaries and key rights asserted in the claims."
)

# ---------------------------------------------------------------------------
# Appendix C: Prompts for Similarity Computation (Section 3.2)
# ---------------------------------------------------------------------------

PROMPT_SIMILARITY_TECHNICAL = (
    "Given the technical feature summaries of Patent A and Patent B, assess the "
    "similarity of their technical contributions, focusing on methodologies, "
    "algorithms, and innovation points. Provide a similarity score between 0 and 1, "
    "where 0 indicates no overlap and 1 indicates identical technical features. "
    "Include a brief justification for your assessment. "
    "Output the result in the following format: Score: [numerical score], Reason: [justification]."
)

PROMPT_SIMILARITY_DOMAIN = (
    "Given the application domain summaries of Patent A and Patent B, evaluate the "
    "similarity of their practical contexts, including industries, problem areas, "
    "and potential applications. Provide a similarity score between 0 and 1, "
    "where 0 indicates completely distinct domains and 1 indicates fully shared domains. "
    "Include a brief justification for your assessment. "
    "Output the result in the following format: Score: [numerical score], Reason: [justification]."
)

PROMPT_SIMILARITY_CLAIM = (
    "Given the claim scope summaries of Patent A and Patent B, analyze the similarity "
    "of their legal protection boundaries and key rights asserted in the claims. "
    "Provide a similarity score between 0 and 1, where 0 indicates no overlap in claim "
    "scope and 1 indicates identical claim scope. Include a brief justification for "
    "your assessment. "
    "Output the result in the following format: Score: [numerical score], Reason: [justification]."
)

# ---------------------------------------------------------------------------
# Appendix D: Prompts for Context-Aware Dynamic Weighting (Section 3.3)
# ---------------------------------------------------------------------------

PROMPT_DOMAIN_RELATIONSHIP = (
    "Given the IPC codes of Patent A and Patent B from C_pair (titles, abstracts, "
    "claims, and IPC codes), assess the technical domain relationship between the "
    "two patents. Categorize the relationship as identical (same IPC subclass), "
    "hierarchical (one patent's domain subsumes the other), overlapping (shared IPC "
    "codes), or distinct (no common IPC codes). "
    "Output the result in the following format: Category: [relationship], Explanation: [justification]."
)

PROMPT_INFO_DISTRIBUTION = (
    "Given the similarity scores S_T, S_D, and S_C for Patent A and Patent B, "
    "analyze the distribution pattern of these scores. Identify the pattern as "
    "uniform similarity (all scores are similar), dimension dominance (one score "
    "is significantly higher), or complementary dimensions (high similarity in one "
    "dimension offsets lower similarity in others). "
    "Output the result in the following format: Pattern: [pattern], Justification: [explanation]."
)

PROMPT_DIMENSION_RELEVANCE = (
    "Given the context of Patent A and Patent B from C_pair (titles, abstracts, "
    "claims, and IPC codes) and their domain relationship R_domain, assess the "
    "relative importance of technical features, application domains, and claim scope "
    "for evaluating their similarity. Assign relevance scores between 0 and 1 to each "
    "dimension, ensuring the sum equals 1. "
    "Output the result in the following format: "
    "Scores: [technical features: score, application domains: score, claim scope: score], "
    "Explanation: [justification]."
)

PROMPT_CROSS_VALIDATION = (
    "Given the dimension relevance scores (A_rel) and the actual similarity score "
    "distribution (D_info), assess how well these two align. If they strongly agree "
    "(i.e., the most important predicted dimension matches the dimension with the "
    "highest similarity), assign a robustness score close to 1. If they partially "
    "agree or conflict, assign a lower robustness score accordingly. "
    "Output the result in the following format: Metric: [score], Justification: [explanation]."
)

PROMPT_WEIGHT_DERIVATION = (
    "Given the domain relationship R_domain, similarity distribution pattern D_info, "
    "relevance scores A_rel, and robustness metric V_cross for Patent A and Patent B, "
    "integrate these inputs to determine the final weights for technical features w_T, "
    "application domains w_D, and claim scope w_C, ensuring w_T + w_D + w_C = 1. "
    "Provide a textual justification. "
    "Output the result in the following format: "
    "Weights: [w_T: score, w_D: score, w_C: score], Justification: [explanation]."
)

# ---------------------------------------------------------------------------
# Appendix E: Prompt for Final Similarity Score Calculation (Section 3.4)
# ---------------------------------------------------------------------------

PROMPT_FINAL_SCORE = (
    "Calculate the final similarity score S_final using the formula "
    "S_final = w_T * S_T + w_D * S_D + w_C * S_C, where S_T, S_D, and S_C are "
    "the similarity scores for technical, application domains, and claim scope, "
    "respectively, and w_T, w_D, and w_C are their corresponding weights. "
    "Ensure that the result is a numerical value between 0 and 1, and return the "
    "value rounded to three decimal places. "
    "Output the result in the following format. Patent_Similarity_MAR :[score]"
)

# ---------------------------------------------------------------------------
# Appendix G & Section 5.2: Prompting Baseline Templates
# ---------------------------------------------------------------------------

PROMPT_BASELINE_IO = (
    "Evaluate the overall similarity between Patent A and Patent B on a scale from "
    "0.0 (completely different) to 1.0 (identical). "
    "Output only the result in the following format: Score: [numerical score]"
)

PROMPT_BASELINE_COT = (
    "You are an expert patent analyst. Your task is to evaluate the similarity "
    "between two patent documents, Patent A and Patent B.\n"
    "Instructions:\n"
    "1. Analyze the technical field, core innovation, and claim scope of both patents.\n"
    "2. Compare the similarities and differences step-by-step.\n"
    "3. Based on the reasoning, determine a similarity score between 0.0 "
    "(completely different) and 1.0 (identical).\n"
    "Output the result in the following format:\n"
    "Reasoning: [Your step-by-step analysis]\n"
    "Score: [numerical score]"
)

PROMPT_BASELINE_COD = (
    "You are an expert patent analyst. Evaluate the similarity between Patent A and "
    "Patent B on a scale from 0.0 (completely different) to 1.0 (identical). "
    "Think step by step, but keep each intermediate reasoning step concise (at most "
    "5 to 10 words per draft point) before giving the final score.\n"
    "Output the result in the following format:\n"
    "Draft: [Concise bullet points]\n"
    "Score: [numerical score]"
)

PROMPT_BASELINE_TOT_BRANCH = (
    "You are an expert patent analyst exploring one distinct evaluation hypothesis "
    "for the similarity between Patent A and Patent B (Perspective: {perspective}). "
    "Analyze how strongly the two patents align from this perspective, note key "
    "caveats, and propose a candidate similarity score between 0.0 and 1.0.\n"
    "Output the result in the following format:\n"
    "Reasoning: [Concise branch analysis]\n"
    "Score: [numerical score]"
)

PROMPT_BASELINE_TOT_AGGREGATE = (
    "You are a senior patent examiner synthesizing multiple reasoning branches "
    "comparing Patent A and Patent B. Evaluate the merits and consistency of each "
    "candidate reasoning path below, select or refine the strongest synthesis, and "
    "produce a final overall similarity score between 0.0 and 1.0.\n"
    "Output the result in the following format:\n"
    "Reasoning: [Synthesis of the best reasoning path]\n"
    "Score: [numerical score]"
)


# ---------------------------------------------------------------------------
# Prompt Builder Helpers
# ---------------------------------------------------------------------------


def build_feature_extraction_prompt(patent: PatentDocument, dimension: str) -> str:
    """Build prompt for extracting T(P), D(P), or C(P) from a patent document."""
    instruction_map = {
        "technical": PROMPT_EXTRACT_TECHNICAL,
        "domain": PROMPT_EXTRACT_DOMAIN,
        "claim": PROMPT_EXTRACT_CLAIM,
    }
    if dimension not in instruction_map:
        raise ValueError(f"Unknown dimension '{dimension}'. Expected one of {list(instruction_map)}.")
    return (
        f"{instruction_map[dimension]}\n\n"
        f"Patent Document ({patent.patent_id}):\n"
        f"{patent.format_for_extraction()}"
    )


def build_aspect_similarity_prompt(summary_a: str, summary_b: str, dimension: str) -> str:
    """Build prompt for computing S_T, S_D, or S_C from extracted summaries."""
    instruction_map = {
        "technical": (PROMPT_SIMILARITY_TECHNICAL, "Technical Feature Summary"),
        "domain": (PROMPT_SIMILARITY_DOMAIN, "Application Domain Summary"),
        "claim": (PROMPT_SIMILARITY_CLAIM, "Claim Scope Summary"),
    }
    if dimension not in instruction_map:
        raise ValueError(f"Unknown dimension '{dimension}'. Expected one of {list(instruction_map)}.")
    instruction, label = instruction_map[dimension]
    return (
        f"{instruction}\n\n"
        f"Patent A {label}:\n{summary_a.strip()}\n\n"
        f"Patent B {label}:\n{summary_b.strip()}"
    )


def build_domain_relationship_prompt(pair: PatentPair) -> str:
    """Build prompt for Stage D.1: Domain Relationship Analysis (f_rel)."""
    return f"{PROMPT_DOMAIN_RELATIONSHIP}\n\nC_pair:\n{pair.format_context_pair()}"


def build_info_distribution_prompt(s_t: float, s_d: float, s_c: float) -> str:
    """Build prompt for Stage D.2: Information Distribution Analysis (f_dist)."""
    return (
        f"{PROMPT_INFO_DISTRIBUTION}\n\n"
        f"Similarity Scores:\n"
        f"- Technical Features Similarity (S_T): {s_t:.4f}\n"
        f"- Application Domains Similarity (S_D): {s_d:.4f}\n"
        f"- Claim Scope Similarity (S_C): {s_c:.4f}"
    )


def build_dimension_relevance_prompt(pair: PatentPair, r_domain: DomainRelationship) -> str:
    """Build prompt for Stage D.3: Dimension Relevance Assessment (f_assess)."""
    return (
        f"{PROMPT_DIMENSION_RELEVANCE}\n\n"
        f"C_pair:\n{pair.format_context_pair()}\n\n"
        f"Domain Relationship (R_domain):\n"
        f"Category: {r_domain.category}\n"
        f"Explanation: {r_domain.explanation}"
    )


def build_cross_validation_prompt(
    a_rel: DimensionRelevance,
    d_info: InfoDistribution,
    s_t: float,
    s_d: float,
    s_c: float,
) -> str:
    """Build prompt for Stage D.4: Cross-validation Reasoning (f_valid)."""
    return (
        f"{PROMPT_CROSS_VALIDATION}\n\n"
        f"Dimension Relevance Scores (A_rel):\n"
        f"- technical features: {a_rel.technical:.4f}\n"
        f"- application domains: {a_rel.domain:.4f}\n"
        f"- claim scope: {a_rel.claim:.4f}\n"
        f"Explanation: {a_rel.explanation}\n\n"
        f"Actual Similarity Score Distribution (D_info):\n"
        f"- S_T: {s_t:.4f}, S_D: {s_d:.4f}, S_C: {s_c:.4f}\n"
        f"- Pattern: {d_info.pattern}\n"
        f"- Justification: {d_info.justification}"
    )


def build_weight_derivation_prompt(
    r_domain: DomainRelationship,
    d_info: InfoDistribution,
    a_rel: DimensionRelevance,
    v_cross_score: float,
    v_cross_justification: str,
) -> str:
    """Build prompt for Stage D.5: Weight Derivation and Justification (f_integrate)."""
    return (
        f"{PROMPT_WEIGHT_DERIVATION}\n\n"
        f"Domain Relationship (R_domain): {r_domain.category} ({r_domain.explanation})\n"
        f"Information Distribution (D_info): {d_info.pattern} ({d_info.justification})\n"
        f"Dimension Relevance (A_rel): "
        f"[technical features: {a_rel.technical:.4f}, "
        f"application domains: {a_rel.domain:.4f}, "
        f"claim scope: {a_rel.claim:.4f}] ({a_rel.explanation})\n"
        f"Cross-Validation Robustness (V_cross): {v_cross_score:.4f} ({v_cross_justification})"
    )


def build_final_score_prompt(
    s_t: float,
    s_d: float,
    s_c: float,
    weights: DynamicWeights,
) -> str:
    """Build prompt for Appendix E final similarity calculation."""
    return (
        f"{PROMPT_FINAL_SCORE}\n\n"
        f"Inputs:\n"
        f"- S_T = {s_t:.4f}, w_T = {weights.w_technical:.4f}\n"
        f"- S_D = {s_d:.4f}, w_D = {weights.w_domain:.4f}\n"
        f"- S_C = {s_c:.4f}, w_C = {weights.w_claim:.4f}"
    )


def build_few_shot_prompt(pair: PatentPair, exemplars: Sequence[PatentPair]) -> str:
    """Build Appendix G.2 3-shot Few-shot prompt."""
    lines = [
        "Evaluate the similarity between two patents on a scale of 0.0 to 1.0. "
        "Here are three examples:",
        "",
    ]
    for idx, ex in enumerate(exemplars, start=1):
        score = ex.ground_truth if ex.ground_truth is not None else 0.5
        if score <= 0.35:
            label = "Low Similarity"
        elif score <= 0.65:
            label = "Medium Similarity"
        else:
            label = "High Similarity"
        lines.append(f"Example {idx}:")
        lines.append(f"Patent A:\n{ex.patent_a.format_for_extraction()}")
        lines.append(f"Patent B:\n{ex.patent_b.format_for_extraction()}")
        lines.append(f"Score: {score:.2f} ({label})")
        lines.append("")
    lines.append("Task:")
    lines.append(f"Patent A:\n{pair.patent_a.format_for_extraction()}")
    lines.append(f"Patent B:\n{pair.patent_b.format_for_extraction()}")
    lines.append("Score:")
    return "\n".join(lines)
