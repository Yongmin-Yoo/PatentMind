"""Core implementation of PatentMind: Multi-Aspect Reasoning Graph (MARG).

Implements Sections 3.1 to 3.4 and Figure 3 of:
"PatentMind: A Multi-Aspect Reasoning Graph for Patent Similarity Evaluation"
(Findings of ACL 2026).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from tqdm import tqdm

from patentmind.llm_client import BaseLLMClient, LLMResponse
from patentmind.parsers import (
    clamp01,
    parse_cross_validation,
    parse_dimension_relevance,
    parse_domain_relationship,
    parse_final_score,
    parse_info_distribution,
    parse_similarity_output,
    parse_weight_derivation,
)
from patentmind.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    build_aspect_similarity_prompt,
    build_cross_validation_prompt,
    build_dimension_relevance_prompt,
    build_domain_relationship_prompt,
    build_feature_extraction_prompt,
    build_final_score_prompt,
    build_info_distribution_prompt,
    build_weight_derivation_prompt,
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

VALID_ABLATIONS = (
    "full",
    "equal_weight",
    "wo_claim",
    "wo_technical",
    "wo_domain",
    "claim_only",
    "technical_only",
    "domain_only",
)


@dataclass
class MARGConfig:
    """Execution settings for PatentMindMARG."""

    parallel_steps: bool = True
    max_workers: int = 4
    use_llm_final_score: bool = False
    cache_features: bool = True
    ablation: str = "full"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    def __post_init__(self) -> None:
        if self.ablation not in VALID_ABLATIONS:
            raise ValueError(
                f"Invalid ablation '{self.ablation}'. Expected one of {VALID_ABLATIONS}."
            )


def compute_ablation_score(
    s_t: float,
    s_d: float,
    s_c: float,
    w_t: float,
    w_d: float,
    w_c: float,
    ablation: str = "full",
) -> float:
    """Compute final similarity score under Eq. (3) or any Section 6.1 ablation variant."""
    if ablation not in VALID_ABLATIONS:
        raise ValueError(f"Invalid ablation '{ablation}'. Expected one of {VALID_ABLATIONS}.")

    if ablation == "full":
        total = w_t + w_d + w_c
        if total <= 1e-12:
            return clamp01((s_t + s_d + s_c) / 3.0)
        return clamp01((w_t * s_t + w_d * s_d + w_c * s_c) / total)
    if ablation == "equal_weight":
        return clamp01((s_t + s_d + s_c) / 3.0)
    if ablation == "wo_claim":
        denom = w_t + w_d
        return clamp01((w_t * s_t + w_d * s_d) / denom if denom > 1e-12 else 0.5 * (s_t + s_d))
    if ablation == "wo_technical":
        denom = w_d + w_c
        return clamp01((w_d * s_d + w_c * s_c) / denom if denom > 1e-12 else 0.5 * (s_d + s_c))
    if ablation == "wo_domain":
        denom = w_t + w_c
        return clamp01((w_t * s_t + w_c * s_c) / denom if denom > 1e-12 else 0.5 * (s_t + s_c))
    if ablation == "claim_only":
        return clamp01(s_c)
    if ablation == "technical_only":
        return clamp01(s_t)
    if ablation == "domain_only":
        return clamp01(s_d)
    raise AssertionError(f"Unhandled ablation: {ablation}")


def apply_ablation_to_record(record: MARGResult | dict[str, Any], ablation: str) -> float:
    """Recompute an ablation score directly from a saved MARGResult (zero API calls)."""
    if isinstance(record, MARGResult):
        s_t = record.similarity_technical.score
        s_d = record.similarity_domain.score
        s_c = record.similarity_claim.score
        w_t, w_d, w_c = record.weights_tuple()
    else:
        s_t = float(record["similarity_technical"]["score"])
        s_d = float(record["similarity_domain"]["score"])
        s_c = float(record["similarity_claim"]["score"])
        dw = (record.get("dynamic_weighting") or {}).get("dynamic_weights")
        if dw:
            w_t = float(dw["w_technical"])
            w_d = float(dw["w_domain"])
            w_c = float(dw["w_claim"])
        else:
            w_t = w_d = w_c = 1.0 / 3.0
    return compute_ablation_score(s_t, s_d, s_c, w_t, w_d, w_c, ablation=ablation)


class PatentMindMARG:
    """Multi-Aspect Reasoning Graph (MARG) engine for patent similarity evaluation."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        config: Optional[MARGConfig] = None,
    ) -> None:
        self.llm = llm_client
        self.config = config or MARGConfig()
        self._feature_cache: dict[str, ExtractedFeatures] = {}
        self._cache_lock = threading.Lock()

    def _call(self, step: str, prompt: str) -> tuple[LLMResponse, LLMCallRecord]:
        resp = self.llm.complete(prompt, system_prompt=self.config.system_prompt)
        record = LLMCallRecord(
            step=step,
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            latency_ms=resp.latency_ms,
            finish_reason=resp.finish_reason,
            raw_output=resp.text,
        )
        return resp, record

    def _cache_key(self, patent: PatentDocument) -> str:
        return f"{patent.patent_id}::{hash(patent.format_for_extraction())}"

    # ------------------------------------------------------------------
    # Section 3.1: Multi-Dimensional Feature Extraction (T, D, C)
    # ------------------------------------------------------------------

    def extract_features(
        self, patent: PatentDocument
    ) -> tuple[ExtractedFeatures, list[LLMCallRecord]]:
        """Extract T(P), D(P), and C(P) for a single patent document."""
        cache_key = self._cache_key(patent)
        if self.config.cache_features:
            with self._cache_lock:
                cached = self._feature_cache.get(cache_key)
                if cached is not None:
                    return cached, []

        dims = ("technical", "domain", "claim")

        def _extract_one(dim: str) -> tuple[str, str, LLMCallRecord]:
            prompt = build_feature_extraction_prompt(patent, dim)
            resp, rec = self._call(f"extract_{dim}_{patent.patent_id}", prompt)
            return dim, resp.text, rec

        results: dict[str, str] = {}
        records: list[LLMCallRecord] = []

        if self.config.parallel_steps:
            with ThreadPoolExecutor(max_workers=min(3, self.config.max_workers)) as pool:
                for dim, text, rec in pool.map(_extract_one, dims):
                    results[dim] = text
                    records.append(rec)
        else:
            for dim in dims:
                _, text, rec = _extract_one(dim)
                results[dim] = text
                records.append(rec)

        features = ExtractedFeatures(
            patent_id=patent.patent_id,
            technical_features=results["technical"],
            application_domains=results["domain"],
            claim_scope=results["claim"],
        )
        if self.config.cache_features:
            with self._cache_lock:
                self._feature_cache[cache_key] = features
        return features, records

    # ------------------------------------------------------------------
    # Section 3.2: Dimension-wise Similarity Computation (S_T, S_D, S_C)
    # ------------------------------------------------------------------

    def compute_aspect_similarities(
        self,
        features_a: ExtractedFeatures,
        features_b: ExtractedFeatures,
    ) -> tuple[AspectSimilarity, AspectSimilarity, AspectSimilarity, list[LLMCallRecord]]:
        """Compute S_T, S_D, and S_C independently in parallel or sequentially."""
        tasks = [
            ("technical", features_a.technical_features, features_b.technical_features),
            ("domain", features_a.application_domains, features_b.application_domains),
            ("claim", features_a.claim_scope, features_b.claim_scope),
        ]

        def _score_one(item: tuple[str, str, str]) -> tuple[AspectSimilarity, LLMCallRecord]:
            dim, sum_a, sum_b = item
            prompt = build_aspect_similarity_prompt(sum_a, sum_b, dim)
            resp, rec = self._call(f"similarity_{dim}", prompt)
            score, reason = parse_similarity_output(resp.text)
            return AspectSimilarity(dimension=dim, score=score, reason=reason, raw_output=resp.text), rec

        scored: dict[str, AspectSimilarity] = {}
        records: list[LLMCallRecord] = []

        if self.config.parallel_steps:
            with ThreadPoolExecutor(max_workers=min(3, self.config.max_workers)) as pool:
                for aspect_sim, rec in pool.map(_score_one, tasks):
                    scored[aspect_sim.dimension] = aspect_sim
                    records.append(rec)
        else:
            for item in tasks:
                aspect_sim, rec = _score_one(item)
                scored[aspect_sim.dimension] = aspect_sim
                records.append(rec)

        return scored["technical"], scored["domain"], scored["claim"], records

    # ------------------------------------------------------------------
    # Section 3.3: Context-Aware Dynamic Weighting DAG G = (V, E)
    # ------------------------------------------------------------------

    def run_dynamic_weighting(
        self,
        pair: PatentPair,
        s_t: float,
        s_d: float,
        s_c: float,
    ) -> tuple[DynamicWeightingTrace, list[LLMCallRecord]]:
        """Execute the 5-stage DAG from Figure 3 and Appendix D:

        Branch 1: f_rel(C_pair) -> R_domain -> f_assess(C_pair, R_domain) -> A_rel
        Branch 2: f_dist(S_T, S_D, S_C) -> D_info
        Join 1:   f_valid(A_rel, D_info) -> V_cross
        Join 2:   f_integrate(R_domain, D_info, A_rel, V_cross) -> (w_T, w_D, w_C, J)
        """
        records: list[LLMCallRecord] = []

        def _branch_domain_and_relevance() -> tuple[DomainRelationship, DimensionRelevance, list[LLMCallRecord]]:
            local_recs: list[LLMCallRecord] = []
            # D.1: Domain Relationship Analysis (f_rel)
            resp_rel, rec_rel = self._call("f_rel", build_domain_relationship_prompt(pair))
            local_recs.append(rec_rel)
            cat, exp = parse_domain_relationship(resp_rel.text)
            r_domain = DomainRelationship(category=cat, explanation=exp, raw_output=resp_rel.text)

            # D.3: Dimension Relevance Assessment (f_assess)
            resp_assess, rec_assess = self._call(
                "f_assess", build_dimension_relevance_prompt(pair, r_domain)
            )
            local_recs.append(rec_assess)
            (rel_t, rel_d, rel_c), rel_exp = parse_dimension_relevance(resp_assess.text)
            a_rel = DimensionRelevance(
                technical=rel_t,
                domain=rel_d,
                claim=rel_c,
                explanation=rel_exp,
                raw_output=resp_assess.text,
            )
            return r_domain, a_rel, local_recs

        def _branch_info_distribution() -> tuple[InfoDistribution, LLMCallRecord]:
            # D.2: Information Distribution Analysis (f_dist)
            resp_dist, rec_dist = self._call("f_dist", build_info_distribution_prompt(s_t, s_d, s_c))
            pat, just = parse_info_distribution(resp_dist.text)
            return InfoDistribution(pattern=pat, justification=just, raw_output=resp_dist.text), rec_dist

        if self.config.parallel_steps:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_branch1 = pool.submit(_branch_domain_and_relevance)
                fut_branch2 = pool.submit(_branch_info_distribution)
                r_domain, a_rel, branch1_recs = fut_branch1.result()
                d_info, rec_dist = fut_branch2.result()
            records.extend(branch1_recs)
            records.append(rec_dist)
        else:
            r_domain, a_rel, branch1_recs = _branch_domain_and_relevance()
            d_info, rec_dist = _branch_info_distribution()
            records.extend(branch1_recs)
            records.append(rec_dist)

        # D.4: Cross-validation Reasoning (f_valid)
        resp_valid, rec_valid = self._call(
            "f_valid", build_cross_validation_prompt(a_rel, d_info, s_t, s_d, s_c)
        )
        records.append(rec_valid)
        v_score, v_just = parse_cross_validation(resp_valid.text)
        v_cross = CrossValidation(score=v_score, justification=v_just, raw_output=resp_valid.text)

        # D.5: Weight Derivation and Justification (f_integrate)
        resp_int, rec_int = self._call(
            "f_integrate",
            build_weight_derivation_prompt(r_domain, d_info, a_rel, v_cross.score, v_cross.justification),
        )
        records.append(rec_int)
        (w_t, w_d, w_c), w_just = parse_weight_derivation(resp_int.text)
        dyn_weights = DynamicWeights(
            w_technical=w_t,
            w_domain=w_d,
            w_claim=w_c,
            justification=w_just,
            raw_output=resp_int.text,
        )

        trace = DynamicWeightingTrace(
            domain_relationship=r_domain,
            info_distribution=d_info,
            dimension_relevance=a_rel,
            cross_validation=v_cross,
            dynamic_weights=dyn_weights,
        )
        return trace, records

    # ------------------------------------------------------------------
    # End-to-End Evaluation
    # ------------------------------------------------------------------

    def evaluate_pair(self, pair: PatentPair) -> MARGResult:
        """Run the full MARG pipeline on a single patent pair."""
        t0 = time.perf_counter()
        all_records: list[LLMCallRecord] = []

        # Stage 1: Multi-Dimensional Feature Extraction for Patent A and Patent B
        if self.config.parallel_steps:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_a = pool.submit(self.extract_features, pair.patent_a)
                fut_b = pool.submit(self.extract_features, pair.patent_b)
                features_a, recs_a = fut_a.result()
                features_b, recs_b = fut_b.result()
            all_records.extend(recs_a)
            all_records.extend(recs_b)
        else:
            features_a, recs_a = self.extract_features(pair.patent_a)
            features_b, recs_b = self.extract_features(pair.patent_b)
            all_records.extend(recs_a)
            all_records.extend(recs_b)

        # Stage 2: Dimension-wise Similarity Computation
        sim_t, sim_d, sim_c, sim_recs = self.compute_aspect_similarities(features_a, features_b)
        all_records.extend(sim_recs)

        # Stage 3: Context-Aware Dynamic Weighting (skipped only for static/single ablations)
        needs_dynamic_weights = self.config.ablation in {
            "full",
            "wo_claim",
            "wo_technical",
            "wo_domain",
        }
        dw_trace: Optional[DynamicWeightingTrace] = None
        if needs_dynamic_weights:
            dw_trace, dw_recs = self.run_dynamic_weighting(
                pair, sim_t.score, sim_d.score, sim_c.score
            )
            all_records.extend(dw_recs)
            w_t = dw_trace.dynamic_weights.w_technical
            w_d = dw_trace.dynamic_weights.w_domain
            w_c = dw_trace.dynamic_weights.w_claim
        else:
            w_t = w_d = w_c = 1.0 / 3.0

        # Stage 4: Final Similarity Calculation (Section 3.4 Eq. 3)
        final_score = compute_ablation_score(
            sim_t.score,
            sim_d.score,
            sim_c.score,
            w_t,
            w_d,
            w_c,
            ablation=self.config.ablation,
        )

        # Optional Appendix E LLM-computed score verification
        llm_final_score: Optional[float] = None
        if self.config.use_llm_final_score and dw_trace is not None and self.config.ablation == "full":
            resp_final, rec_final = self._call(
                "final_score_llm",
                build_final_score_prompt(
                    sim_t.score, sim_d.score, sim_c.score, dw_trace.dynamic_weights
                ),
            )
            all_records.append(rec_final)
            llm_final_score = parse_final_score(resp_final.text)

        total_latency_ms = (time.perf_counter() - t0) * 1000.0
        prompt_tokens = sum(r.prompt_tokens for r in all_records)
        completion_tokens = sum(r.completion_tokens for r in all_records)
        total_tokens = sum(r.total_tokens for r in all_records)

        return MARGResult(
            pair_id=pair.pair_id,
            patent_a_id=pair.patent_a.patent_id,
            patent_b_id=pair.patent_b.patent_id,
            model=self.llm.config.model,
            ablation=self.config.ablation,
            features_a=features_a,
            features_b=features_b,
            similarity_technical=sim_t,
            similarity_domain=sim_d,
            similarity_claim=sim_c,
            dynamic_weighting=dw_trace,
            final_score=final_score,
            llm_final_score=llm_final_score,
            ground_truth=pair.ground_truth,
            ipc_codes_a=list(pair.patent_a.ipc_codes),
            ipc_codes_b=list(pair.patent_b.ipc_codes),
            api_calls=len(all_records),
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            total_latency_ms=total_latency_ms,
            call_logs=all_records,
        )

    def evaluate_dataset(
        self,
        pairs: Sequence[PatentPair],
        show_progress: bool = True,
    ) -> list[MARGResult]:
        """Evaluate a sequence of patent pairs."""
        iterator = tqdm(pairs, desc=f"PatentMind ({self.config.ablation})") if show_progress else pairs
        return [self.evaluate_pair(pair) for pair in iterator]
