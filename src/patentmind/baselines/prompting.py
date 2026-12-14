"""Prompting-based baseline methods from Section 5.2 (Table 3) and Appendix G.

Implements:
- I/O Prompting (io)
- 3-Shot Few-shot Prompting (few_shot, Appendix G.2)
- Chain-of-Thought (cot, Appendix G.1)
- Self-Consistency w/ CoT (self_consistency)
- Tree-of-Thought (tot)
- Chain-of-Draft (cod)
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import numpy as np
from tqdm import tqdm

from patentmind.llm_client import BaseLLMClient
from patentmind.parsers import parse_baseline_score
from patentmind.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    PROMPT_BASELINE_COD,
    PROMPT_BASELINE_COT,
    PROMPT_BASELINE_IO,
    PROMPT_BASELINE_TOT_AGGREGATE,
    PROMPT_BASELINE_TOT_BRANCH,
    build_few_shot_prompt,
)
from patentmind.schemas import PatentPair

VALID_PROMPTING_STRATEGIES = (
    "io",
    "few_shot",
    "cot",
    "self_consistency",
    "tot",
    "cod",
)


@dataclass
class BaselinePrediction:
    """Output record for a single patent pair under a prompting baseline."""

    pair_id: str
    strategy: str
    model: str
    final_score: float
    reasoning: str
    ground_truth: Optional[float]
    api_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_latency_ms: float
    raw_outputs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_default_exemplars(
    dataset: Sequence[PatentPair],
    exclude_pair_id: str,
    n_shots: int = 3,
) -> list[PatentPair]:
    """Pick representative Low / Medium / High labeled pairs excluding the target pair."""
    candidates = [
        p for p in dataset if p.pair_id != exclude_pair_id and p.ground_truth is not None
    ]
    if len(candidates) <= n_shots:
        return candidates

    ordered = sorted(candidates, key=lambda p: float(p.ground_truth or 0.0))
    if n_shots == 3:
        return [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    indices = np.linspace(0, len(ordered) - 1, num=n_shots, dtype=int)
    return [ordered[int(i)] for i in indices]


class PromptingBaselineRunner:
    """Runner for all Section 5.2 prompting strategies."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        sc_samples: int = 5,
        sc_temperature: float = 0.7,
        parallel_branches: bool = True,
    ) -> None:
        self.llm = llm_client
        self.system_prompt = system_prompt
        self.sc_samples = sc_samples
        self.sc_temperature = sc_temperature
        self.parallel_branches = parallel_branches

    @staticmethod
    def _format_pair_block(pair: PatentPair) -> str:
        return (
            "Input:\n"
            f"- Patent A:\n{pair.patent_a.format_for_extraction()}\n\n"
            f"- Patent B:\n{pair.patent_b.format_for_extraction()}"
        )

    def evaluate_pair(
        self,
        pair: PatentPair,
        strategy: str,
        exemplars: Optional[Sequence[PatentPair]] = None,
    ) -> BaselinePrediction:
        if strategy not in VALID_PROMPTING_STRATEGIES:
            raise ValueError(
                f"Unknown prompting strategy '{strategy}'. Expected one of {VALID_PROMPTING_STRATEGIES}."
            )

        t0 = time.perf_counter()
        raw_outputs: list[str] = []
        p_tok = c_tok = t_tok = 0

        if strategy == "io":
            prompt = f"{PROMPT_BASELINE_IO}\n\n{self._format_pair_block(pair)}"
            resp = self.llm.complete(prompt, system_prompt=self.system_prompt)
            score, reasoning = parse_baseline_score(resp.text)
            raw_outputs.append(resp.text)
            p_tok, c_tok, t_tok = resp.prompt_tokens, resp.completion_tokens, resp.total_tokens

        elif strategy == "few_shot":
            shots = list(exemplars or [])
            prompt = build_few_shot_prompt(pair, shots)
            resp = self.llm.complete(prompt, system_prompt=self.system_prompt)
            score, reasoning = parse_baseline_score(resp.text)
            raw_outputs.append(resp.text)
            p_tok, c_tok, t_tok = resp.prompt_tokens, resp.completion_tokens, resp.total_tokens

        elif strategy == "cot":
            prompt = f"{PROMPT_BASELINE_COT}\n\n{self._format_pair_block(pair)}"
            resp = self.llm.complete(prompt, system_prompt=self.system_prompt)
            score, reasoning = parse_baseline_score(resp.text)
            raw_outputs.append(resp.text)
            p_tok, c_tok, t_tok = resp.prompt_tokens, resp.completion_tokens, resp.total_tokens

        elif strategy == "cod":
            prompt = f"{PROMPT_BASELINE_COD}\n\n{self._format_pair_block(pair)}"
            resp = self.llm.complete(prompt, system_prompt=self.system_prompt)
            score, reasoning = parse_baseline_score(resp.text)
            raw_outputs.append(resp.text)
            p_tok, c_tok, t_tok = resp.prompt_tokens, resp.completion_tokens, resp.total_tokens

        elif strategy == "self_consistency":
            prompt = f"{PROMPT_BASELINE_COT}\n\n{self._format_pair_block(pair)}"
            base_seed = self.llm.config.seed if self.llm.config.seed is not None else 42

            def _sample(i: int):
                return self.llm.complete(
                    prompt,
                    system_prompt=self.system_prompt,
                    temperature=self.sc_temperature,
                    seed=base_seed + i,
                )

            if self.parallel_branches:
                with ThreadPoolExecutor(max_workers=min(self.sc_samples, 5)) as pool:
                    resps = list(pool.map(_sample, range(self.sc_samples)))
            else:
                resps = [_sample(i) for i in range(self.sc_samples)]

            scores = []
            reasons = []
            for r in resps:
                s, reas = parse_baseline_score(r.text)
                scores.append(s)
                reasons.append(reas)
                raw_outputs.append(r.text)
                p_tok += r.prompt_tokens
                c_tok += r.completion_tokens
                t_tok += r.total_tokens
            score = float(np.mean(scores))
            reasoning = f"Mean over {len(scores)} CoT samples ({[round(x, 3) for x in scores]}). Sample 1: {reasons[0]}"

        elif strategy == "tot":
            perspectives = (
                "Core technical mechanism and algorithmic equivalence",
                "Practical application domain and problem context",
                "Legal claim boundaries and scope of protection",
            )
            pair_block = self._format_pair_block(pair)

            def _branch(persp: str):
                b_prompt = (
                    f"{PROMPT_BASELINE_TOT_BRANCH.format(perspective=persp)}\n\n{pair_block}"
                )
                return persp, self.llm.complete(b_prompt, system_prompt=self.system_prompt)

            if self.parallel_branches:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    branches = list(pool.map(_branch, perspectives))
            else:
                branches = [_branch(p) for p in perspectives]

            branch_summaries = []
            for persp, r in branches:
                raw_outputs.append(r.text)
                p_tok += r.prompt_tokens
                c_tok += r.completion_tokens
                t_tok += r.total_tokens
                branch_summaries.append(f"Branch ({persp}):\n{r.text}")

            agg_prompt = (
                f"{PROMPT_BASELINE_TOT_AGGREGATE}\n\n"
                + "\n\n".join(branch_summaries)
            )
            agg_resp = self.llm.complete(agg_prompt, system_prompt=self.system_prompt)
            raw_outputs.append(agg_resp.text)
            p_tok += agg_resp.prompt_tokens
            c_tok += agg_resp.completion_tokens
            t_tok += agg_resp.total_tokens
            score, reasoning = parse_baseline_score(agg_resp.text)

        else:  # pragma: no cover
            raise AssertionError(f"Unhandled strategy: {strategy}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return BaselinePrediction(
            pair_id=pair.pair_id,
            strategy=strategy,
            model=self.llm.config.model,
            final_score=score,
            reasoning=reasoning,
            ground_truth=pair.ground_truth,
            api_calls=len(raw_outputs),
            total_prompt_tokens=p_tok,
            total_completion_tokens=c_tok,
            total_tokens=t_tok,
            total_latency_ms=latency_ms,
            raw_outputs=raw_outputs,
        )

    def evaluate_dataset(
        self,
        pairs: Sequence[PatentPair],
        strategy: str,
        exemplars: Optional[Sequence[PatentPair]] = None,
        show_progress: bool = True,
    ) -> list[BaselinePrediction]:
        iterator = tqdm(pairs, desc=f"Baseline ({strategy})") if show_progress else pairs
        results: list[BaselinePrediction] = []
        for pair in iterator:
            shots = exemplars
            if strategy == "few_shot" and shots is None:
                shots = select_default_exemplars(pairs, exclude_pair_id=pair.pair_id, n_shots=3)
            results.append(self.evaluate_pair(pair, strategy=strategy, exemplars=shots))
        return results
