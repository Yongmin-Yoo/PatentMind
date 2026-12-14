"""Typed data structures for the PatentMind Multi-Aspect Reasoning Graph (MARG)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class PatentDocument:
    """Structured patent document input containing Title, Abstract, Claims, and IPC codes."""

    patent_id: str
    title: str
    abstract: str
    claims: str
    ipc_codes: list[str] = field(default_factory=list)

    def format_for_extraction(self) -> str:
        """Format Title, Abstract, and Claims for Section 3.1 feature extraction."""
        return (
            f"Title: {self.title.strip()}\n"
            f"Abstract: {self.abstract.strip()}\n"
            f"Claims: {self.claims.strip()}"
        )

    def format_with_ipc(self) -> str:
        """Format Title, Abstract, Claims, and IPC codes for Section 3.3.1 context encoding."""
        ipc_str = ", ".join(self.ipc_codes) if self.ipc_codes else "N/A"
        return (
            f"Title: {self.title.strip()}\n"
            f"IPC Codes: {ipc_str}\n"
            f"Abstract: {self.abstract.strip()}\n"
            f"Claims: {self.claims.strip()}"
        )

    def primary_ipc(self) -> str:
        """Return the primary IPC code or 'UNKNOWN' if none provided."""
        return self.ipc_codes[0].strip().upper() if self.ipc_codes else "UNKNOWN"

    def ipc_section(self) -> str:
        """Return top-level IPC section letter (A-H), or 'UNKNOWN'."""
        code = self.primary_ipc()
        if code and code != "UNKNOWN" and code[0].isalpha():
            return code[0]
        return "UNKNOWN"

    def ipc_subclass(self) -> str:
        """Return 4-character IPC subclass (e.g., G06F, C22B), or 'UNKNOWN'."""
        code = self.primary_ipc().replace(" ", "")
        if len(code) >= 4 and code[0].isalpha() and code[1:3].isdigit() and code[3].isalpha():
            return code[:4]
        return code if code else "UNKNOWN"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_id: str = "PATENT") -> "PatentDocument":
        raw_ipc = data.get("ipc_codes", [])
        if isinstance(raw_ipc, str):
            ipc_codes = [c.strip() for c in raw_ipc.replace(",", ";").split(";") if c.strip()]
        elif isinstance(raw_ipc, list):
            ipc_codes = [str(c).strip() for c in raw_ipc if str(c).strip()]
        else:
            ipc_codes = []
        return cls(
            patent_id=str(data.get("patent_id") or default_id),
            title=str(data.get("title", "")),
            abstract=str(data.get("abstract", "")),
            claims=str(data.get("claims", "")),
            ipc_codes=ipc_codes,
        )


@dataclass
class PatentPair:
    """A pair of patents with optional expert ground truth annotations."""

    pair_id: str
    patent_a: PatentDocument
    patent_b: PatentDocument
    ground_truth: Optional[float] = None
    likert_score: Optional[float] = None
    annotator_scores: Optional[list[float]] = None
    rationale: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def format_context_pair(self) -> str:
        """Encode C_pair = {t, a, c, IPC}_{A, B} as defined in Eq. (2)."""
        return (
            "Patent A:\n"
            f"{self.patent_a.format_with_ipc()}\n\n"
            "Patent B:\n"
            f"{self.patent_b.format_with_ipc()}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "patent_a": self.patent_a.to_dict(),
            "patent_b": self.patent_b.to_dict(),
            "ground_truth": self.ground_truth,
            "likert_score": self.likert_score,
            "annotator_scores": self.annotator_scores,
            "rationale": self.rationale,
            "metadata": self.metadata,
        }


@dataclass
class LLMCallRecord:
    """Audit log for a single LLM invocation."""

    step: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    finish_reason: Optional[str]
    raw_output: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedFeatures:
    """Multi-dimensional extracted representations T(P), D(P), and C(P)."""

    patent_id: str
    technical_features: str
    application_domains: str
    claim_scope: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AspectSimilarity:
    """Dimension-wise similarity score (S_T, S_D, or S_C) with textual rationale."""

    dimension: str
    score: float
    reason: str
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DomainRelationship:
    """Output of f_rel: R_domain in {identical, hierarchical, overlapping, distinct}."""

    category: str
    explanation: str
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InfoDistribution:
    """Output of f_dist: D_info pattern over (S_T, S_D, S_C)."""

    pattern: str
    justification: str
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DimensionRelevance:
    """Output of f_assess: A_rel normalized relevance scores summing to 1."""

    technical: float
    domain: float
    claim: float
    explanation: str
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrossValidation:
    """Output of f_valid: robustness metric V_cross in [0, 1]."""

    score: float
    justification: str
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DynamicWeights:
    """Output of f_integrate: normalized dimension weights (w_T, w_D, w_C) and justification J."""

    w_technical: float
    w_domain: float
    w_claim: float
    justification: str
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DynamicWeightingTrace:
    """Full intermediate trace of the 5-stage dynamic weighting DAG (Section 3.3, Appendix D)."""

    domain_relationship: DomainRelationship
    info_distribution: InfoDistribution
    dimension_relevance: DimensionRelevance
    cross_validation: CrossValidation
    dynamic_weights: DynamicWeights

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_relationship": self.domain_relationship.to_dict(),
            "info_distribution": self.info_distribution.to_dict(),
            "dimension_relevance": self.dimension_relevance.to_dict(),
            "cross_validation": self.cross_validation.to_dict(),
            "dynamic_weights": self.dynamic_weights.to_dict(),
        }


@dataclass
class MARGResult:
    """Complete PatentMind evaluation output for a single patent pair."""

    pair_id: str
    patent_a_id: str
    patent_b_id: str
    model: str
    ablation: str
    features_a: ExtractedFeatures
    features_b: ExtractedFeatures
    similarity_technical: AspectSimilarity
    similarity_domain: AspectSimilarity
    similarity_claim: AspectSimilarity
    dynamic_weighting: Optional[DynamicWeightingTrace]
    final_score: float
    llm_final_score: Optional[float] = None
    ground_truth: Optional[float] = None
    ipc_codes_a: list[str] = field(default_factory=list)
    ipc_codes_b: list[str] = field(default_factory=list)
    api_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    call_logs: list[LLMCallRecord] = field(default_factory=list)

    def weights_tuple(self) -> tuple[float, float, float]:
        if self.dynamic_weighting is None:
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        dw = self.dynamic_weighting.dynamic_weights
        return (dw.w_technical, dw.w_domain, dw.w_claim)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "patent_a_id": self.patent_a_id,
            "patent_b_id": self.patent_b_id,
            "model": self.model,
            "ablation": self.ablation,
            "features_a": self.features_a.to_dict(),
            "features_b": self.features_b.to_dict(),
            "similarity_technical": self.similarity_technical.to_dict(),
            "similarity_domain": self.similarity_domain.to_dict(),
            "similarity_claim": self.similarity_claim.to_dict(),
            "dynamic_weighting": (
                self.dynamic_weighting.to_dict() if self.dynamic_weighting is not None else None
            ),
            "final_score": self.final_score,
            "llm_final_score": self.llm_final_score,
            "ground_truth": self.ground_truth,
            "ipc_codes_a": self.ipc_codes_a,
            "ipc_codes_b": self.ipc_codes_b,
            "api_calls": self.api_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_latency_ms": self.total_latency_ms,
            "call_logs": [c.to_dict() for c in self.call_logs],
        }
