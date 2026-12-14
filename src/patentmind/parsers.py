"""Robust structured-output parsers for PatentMind (Appendices C, D, E, and G)."""

from __future__ import annotations

import re

VALID_DOMAIN_CATEGORIES = ("identical", "hierarchical", "overlapping", "distinct")
VALID_DISTRIBUTION_PATTERNS = (
    "uniform similarity",
    "dimension dominance",
    "complementary dimensions",
)

_FLOAT_PATTERN = r"(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+)"


def clamp01(value: float) -> float:
    """Clamp a floating-point score to [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


def normalize_triplet(a: float, b: float, c: float) -> tuple[float, float, float]:
    """Ensure three non-negative weights sum to 1.0 (fallback to uniform 1/3)."""
    a = max(0.0, float(a))
    b = max(0.0, float(b))
    c = max(0.0, float(c))
    total = a + b + c
    if total <= 1e-12:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (a / total, b / total, c / total)


def _strip_md(text: str) -> str:
    """Remove light markdown formatting markers while preserving underscores in identifiers."""
    cleaned = re.sub(r"[*`]+", "", text)
    cleaned = re.sub(r"(?<!\w)_{2,}|_{2,}(?!\w)", "", cleaned)
    return cleaned.strip()


def _extract_first_unit_float(text: str) -> float | None:
    """Extract the first float in [0, 1] (or percentage like 75%) from text."""
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if pct:
        val = float(pct.group(1))
        if 0.0 <= val <= 100.0:
            return clamp01(val / 100.0)
    match = re.search(rf"(?<![\d.])({_FLOAT_PATTERN})(?![\d.])", text)
    if match:
        return clamp01(float(match.group(1)))
    return None


def parse_similarity_output(text: str) -> tuple[float, str]:
    """Parse Appendix C output: 'Score: [numerical score], Reason: [justification]'."""
    cleaned = _strip_md(text)
    score_match = re.search(
        rf"Score\s*[:=]\s*\[?\s*({_FLOAT_PATTERN})\s*\]?",
        cleaned,
        flags=re.IGNORECASE,
    )
    if score_match:
        score = clamp01(float(score_match.group(1)))
    else:
        fallback = _extract_first_unit_float(cleaned)
        if fallback is None:
            raise ValueError(f"Could not parse similarity score from output: {text!r}")
        score = fallback

    reason_match = re.search(
        r"(?:Reason|Justification|Explanation)\s*[:=]\s*(.+)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    reason = reason_match.group(1).strip() if reason_match else cleaned
    return score, reason


def parse_domain_relationship(text: str) -> tuple[str, str]:
    """Parse Appendix D.1 output: 'Category: [relationship], Explanation: [justification]'."""
    cleaned = _strip_md(text)
    cat_match = re.search(
        r"Category\s*[:=]\s*\[?\s*([A-Za-z_\- ]+?)\s*\]?(?:,|\n|$)",
        cleaned,
        flags=re.IGNORECASE,
    )
    raw_cat = cat_match.group(1).strip().lower() if cat_match else cleaned.lower()

    category = "distinct"
    for valid in VALID_DOMAIN_CATEGORIES:
        if valid in raw_cat:
            category = valid
            break
    else:
        for valid in VALID_DOMAIN_CATEGORIES:
            if valid in cleaned.lower():
                category = valid
                break

    exp_match = re.search(
        r"(?:Explanation|Justification|Reason)\s*[:=]\s*(.+)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    explanation = exp_match.group(1).strip() if exp_match else cleaned
    return category, explanation


def parse_info_distribution(text: str) -> tuple[str, str]:
    """Parse Appendix D.2 output: 'Pattern: [pattern], Justification: [explanation]'."""
    cleaned = _strip_md(text)
    pat_match = re.search(
        r"Pattern\s*[:=]\s*\[?\s*([A-Za-z_\- ]+?)\s*\]?(?:,|\n|$)",
        cleaned,
        flags=re.IGNORECASE,
    )
    raw_pat = pat_match.group(1).strip().lower() if pat_match else cleaned.lower()

    pattern = "uniform similarity"
    for valid in VALID_DISTRIBUTION_PATTERNS:
        if valid in raw_pat:
            pattern = valid
            break
    else:
        lowered = cleaned.lower()
        if "dominan" in lowered:
            pattern = "dimension dominance"
        elif "complement" in lowered:
            pattern = "complementary dimensions"
        elif "uniform" in lowered:
            pattern = "uniform similarity"

    just_match = re.search(
        r"(?:Justification|Explanation|Reason)\s*[:=]\s*(.+)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    justification = just_match.group(1).strip() if just_match else cleaned
    return pattern, justification


def _extract_named_triplet(text: str, key_groups: tuple[tuple[str, ...], ...]) -> tuple[float, float, float]:
    """Extract three named scores from structured output and normalize them to sum to 1."""
    cleaned = _strip_md(text)
    found: list[float | None] = []
    for aliases in key_groups:
        val: float | None = None
        for alias in aliases:
            match = re.search(
                rf"(?:{alias})\s*[:=]\s*\[?\s*({_FLOAT_PATTERN})\s*\]?",
                cleaned,
                flags=re.IGNORECASE,
            )
            if match:
                val = float(match.group(1))
                break
        found.append(val)

    if all(v is not None for v in found):
        return normalize_triplet(found[0], found[1], found[2])  # type: ignore[arg-type]

    # Fallback: bracketed list like [0.4, 0.4, 0.2]
    bracket = re.search(
        rf"\[\s*({_FLOAT_PATTERN})\s*,\s*({_FLOAT_PATTERN})\s*,\s*({_FLOAT_PATTERN})\s*\]",
        cleaned,
    )
    if bracket:
        return normalize_triplet(
            float(bracket.group(1)),
            float(bracket.group(2)),
            float(bracket.group(3)),
        )

    # Secondary fallback: first three floats in [0, 1]
    nums = re.findall(rf"(?<![\d.])({_FLOAT_PATTERN})(?![\d.])", cleaned)
    if len(nums) >= 3:
        return normalize_triplet(float(nums[0]), float(nums[1]), float(nums[2]))

    raise ValueError(f"Could not parse 3-dimension scores/weights from output: {text!r}")


def parse_dimension_relevance(text: str) -> tuple[tuple[float, float, float], str]:
    """Parse Appendix D.3 output: 'Scores: [technical features: ..., application domains: ..., claim scope: ...]'."""
    scores = _extract_named_triplet(
        text,
        key_groups=(
            (r"technical\s+features?", r"technical", r"a_t", r"w_t"),
            (r"application\s+domains?", r"domains?", r"a_d", r"w_d"),
            (r"claim\s+scopes?", r"claims?", r"a_c", r"w_c"),
        ),
    )
    cleaned = _strip_md(text)
    exp_match = re.search(
        r"(?:Explanation|Justification|Reason)\s*[:=]\s*(.+)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    explanation = exp_match.group(1).strip() if exp_match else cleaned
    return scores, explanation


def parse_cross_validation(text: str) -> tuple[float, str]:
    """Parse Appendix D.4 output: 'Metric: [score], Justification: [explanation]'."""
    cleaned = _strip_md(text)
    metric_match = re.search(
        rf"(?:Metric|Robustness(?:\s+Score)?|V_cross|Score)\s*[:=]\s*\[?\s*({_FLOAT_PATTERN})\s*\]?",
        cleaned,
        flags=re.IGNORECASE,
    )
    if metric_match:
        score = clamp01(float(metric_match.group(1)))
    else:
        fallback = _extract_first_unit_float(cleaned)
        if fallback is None:
            raise ValueError(f"Could not parse cross-validation metric from output: {text!r}")
        score = fallback

    just_match = re.search(
        r"(?:Justification|Explanation|Reason)\s*[:=]\s*(.+)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    justification = just_match.group(1).strip() if just_match else cleaned
    return score, justification


def parse_weight_derivation(text: str) -> tuple[tuple[float, float, float], str]:
    """Parse Appendix D.5 output: 'Weights: [w_T: score, w_D: score, w_C: score], Justification: [explanation]'."""
    weights = _extract_named_triplet(
        text,
        key_groups=(
            (r"w_t", r"wt", r"technical\s+features?", r"technical"),
            (r"w_d", r"wd", r"application\s+domains?", r"domains?"),
            (r"w_c", r"wc", r"claim\s+scopes?", r"claims?"),
        ),
    )
    cleaned = _strip_md(text)
    just_match = re.search(
        r"(?:Justification|Explanation|Reason)\s*[:=]\s*(.+)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    justification = just_match.group(1).strip() if just_match else cleaned
    return weights, justification


def parse_final_score(text: str) -> float:
    """Parse Appendix E output: 'Patent_Similarity_MAR :[score]'."""
    cleaned = _strip_md(text)
    match = re.search(
        rf"Patent_Similarity_MAR\s*[:=]\s*\[?\s*({_FLOAT_PATTERN})\s*\]?",
        cleaned,
        flags=re.IGNORECASE,
    )
    if match:
        return clamp01(float(match.group(1)))
    fallback = _extract_first_unit_float(cleaned)
    if fallback is None:
        raise ValueError(f"Could not parse final score from output: {text!r}")
    return fallback


def parse_baseline_score(text: str) -> tuple[float, str]:
    """Parse prompting baseline output (I/O, Few-shot, CoT, ToT, CoD)."""
    cleaned = _strip_md(text)
    score_matches = list(
        re.finditer(
            rf"(?:Final\s+)?Score\s*[:=]\s*\[?\s*({_FLOAT_PATTERN})\s*\]?",
            cleaned,
            flags=re.IGNORECASE,
        )
    )
    if score_matches:
        score = clamp01(float(score_matches[-1].group(1)))
    else:
        # Take the last float in [0, 1] when a baseline omits the explicit 'Score:' tag.
        nums = re.findall(rf"(?<![\d.])({_FLOAT_PATTERN})(?![\d.])", cleaned)
        if not nums:
            raise ValueError(f"Could not parse baseline similarity score from output: {text!r}")
        score = clamp01(float(nums[-1]))

    reason_match = re.search(
        r"(?:Reasoning|Draft|Explanation)\s*[:=]\s*(.+?)(?=\n\s*(?:Final\s+)?Score\s*[:=]|$)",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    reasoning = reason_match.group(1).strip() if reason_match else cleaned
    return score, reasoning
