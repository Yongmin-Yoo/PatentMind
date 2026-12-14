"""PatentMind: A Multi-Aspect Reasoning Graph (MARG) for Patent Similarity Evaluation."""

from patentmind.llm_client import (
    AnthropicClient,
    BaseLLMClient,
    LLMConfig,
    LLMResponse,
    MockLLMClient,
    OpenAICompatibleClient,
    create_llm_client,
)
from patentmind.marg import (
    VALID_ABLATIONS,
    MARGConfig,
    PatentMindMARG,
    apply_ablation_to_record,
    compute_ablation_score,
)
from patentmind.schemas import (
    AspectSimilarity,
    CrossValidation,
    DimensionRelevance,
    DomainRelationship,
    DynamicWeightingTrace,
    DynamicWeights,
    ExtractedFeatures,
    InfoDistribution,
    LLMCallRecord,
    MARGResult,
    PatentDocument,
    PatentPair,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnthropicClient",
    "AspectSimilarity",
    "BaseLLMClient",
    "CrossValidation",
    "DimensionRelevance",
    "DomainRelationship",
    "DynamicWeightingTrace",
    "DynamicWeights",
    "ExtractedFeatures",
    "InfoDistribution",
    "LLMCallRecord",
    "LLMConfig",
    "LLMResponse",
    "MARGConfig",
    "MARGResult",
    "MockLLMClient",
    "OpenAICompatibleClient",
    "PatentDocument",
    "PatentMindMARG",
    "PatentPair",
    "VALID_ABLATIONS",
    "apply_ablation_to_record",
    "compute_ablation_score",
    "create_llm_client",
]
