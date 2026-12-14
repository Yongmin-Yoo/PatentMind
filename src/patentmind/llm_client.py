"""Pluggable LLM clients with retry, latency/token accounting, and offline mock support."""

from __future__ import annotations

import abc
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class LLMConfig:
    """Configuration for LLM inference (defaults match Section 5 of the paper)."""

    provider: str = "openai"  # openai | openai_compatible | anthropic | mock
    model: str = "gpt-4o-mini"
    temperature: float = 0.2
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: Optional[int] = 42
    timeout: float = 60.0
    max_retries: int = 3
    base_url: Optional[str] = None
    api_key: Optional[str] = None


@dataclass
class LLMResponse:
    """Standardized response returned by all LLM client backends."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    finish_reason: Optional[str] = "stop"


class BaseLLMClient(abc.ABC):
    """Abstract base class for LLM providers used by PatentMind."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @abc.abstractmethod
    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        """Execute a single prompt completion."""


class OpenAICompatibleClient(BaseLLMClient):
    """Client for OpenAI API and OpenAI-compatible endpoints (Groq, Together, vLLM, etc.)."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required. Install with `pip install openai`."
            ) from exc

        api_key = config.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY")
        base_url = config.base_url or os.getenv("OPENAI_BASE_URL")
        if not api_key:
            raise RuntimeError(
                "Missing API key. Set OPENAI_API_KEY (or GROQ_API_KEY) in the environment "
                "or pass api_key in LLMConfig."
            )
        kwargs: dict[str, object] = {"api_key": api_key, "timeout": config.timeout}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        temp = self.config.temperature if temperature is None else temperature
        effective_seed = self.config.seed if seed is None else seed

        last_err: Exception | None = None
        for attempt in range(max(1, self.config.max_retries)):
            t0 = time.perf_counter()
            try:
                req: dict[str, object] = {
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": temp,
                    "top_p": self.config.top_p,
                    "max_tokens": self.config.max_tokens,
                }
                if effective_seed is not None:
                    req["seed"] = effective_seed

                resp = self._client.chat.completions.create(**req)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                choice = resp.choices[0]
                usage = resp.usage
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
                return LLMResponse(
                    text=(choice.message.content or "").strip(),
                    model=getattr(resp, "model", self.config.model) or self.config.model,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    latency_ms=latency_ms,
                    finish_reason=getattr(choice, "finish_reason", None),
                )
            except Exception as exc:  # pragma: no cover - network retry path
                last_err = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        raise RuntimeError(f"OpenAI-compatible request failed after retries: {last_err}") from last_err


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models (e.g., claude-3-5-sonnet-20241022)."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "The 'anthropic' package is required for Claude backbones. "
                "Install with `pip install patentmind[anthropic]`."
            ) from exc

        api_key = config.api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing ANTHROPIC_API_KEY. Set it in your environment or pass api_key in LLMConfig."
            )
        self._client = anthropic.Anthropic(api_key=api_key, timeout=config.timeout)

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        del seed  # Anthropic Messages API does not expose a seed parameter.
        temp = self.config.temperature if temperature is None else temperature

        last_err: Exception | None = None
        for attempt in range(max(1, self.config.max_retries)):
            t0 = time.perf_counter()
            try:
                req: dict[str, object] = {
                    "model": self.config.model,
                    "max_tokens": self.config.max_tokens,
                    "temperature": temp,
                    "top_p": self.config.top_p,
                    "messages": [{"role": "user", "content": prompt}],
                }
                if system_prompt:
                    req["system"] = system_prompt
                resp = self._client.messages.create(**req)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                text_parts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
                p_tok = int(getattr(resp.usage, "input_tokens", 0) or 0)
                c_tok = int(getattr(resp.usage, "output_tokens", 0) or 0)
                return LLMResponse(
                    text="\n".join(text_parts).strip(),
                    model=getattr(resp, "model", self.config.model) or self.config.model,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=p_tok + c_tok,
                    latency_ms=latency_ms,
                    finish_reason=getattr(resp, "stop_reason", None),
                )
            except Exception as exc:  # pragma: no cover - network retry path
                last_err = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        raise RuntimeError(f"Anthropic request failed after retries: {last_err}") from last_err


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM client for smoke tests, demos, and unit tests.

    Produces properly formatted Appendix B/C/D/E/G responses using lightweight lexical
    and IPC heuristics, or delegates to a custom `responder` callback when provided.
    """

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        responder: Optional[Callable[[str], str]] = None,
    ) -> None:
        super().__init__(config or LLMConfig(provider="mock", model="mock-gpt-4o-mini"))
        self.responder = responder
        self.call_count = 0

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        stop = {
            "the", "and", "for", "with", "that", "from", "this", "into", "using",
            "patent", "method", "system", "comprising", "claim", "title", "abstract",
            "claims", "summary", "features", "application", "domain", "scope",
        }
        words = re.findall(r"[a-zA-Z]{3,}", text.lower())
        return {w for w in words if w not in stop}

    @classmethod
    def _jaccard(cls, a: str, b: str) -> float:
        ta, tb = cls._tokenize(a), cls._tokenize(b)
        if not ta or not tb:
            return 0.5
        return len(ta & tb) / len(ta | tb)

    @staticmethod
    def _extract_section(prompt: str, marker_a: str, marker_b: str) -> tuple[str, str]:
        idx_a = prompt.find(marker_a)
        idx_b = prompt.find(marker_b)
        if idx_a != -1 and idx_b != -1 and idx_b > idx_a:
            return prompt[idx_a + len(marker_a) : idx_b].strip(), prompt[idx_b + len(marker_b) :].strip()
        return prompt, prompt

    def _heuristic_reply(self, prompt: str) -> str:
        # Appendix E: Final score prompt
        if "Patent_Similarity_MAR" in prompt:
            vals = {}
            for name in ("S_T", "S_D", "S_C", "w_T", "w_D", "w_C"):
                m = re.search(rf"{name}\s*=\s*([0-9.]+)", prompt)
                vals[name] = float(m.group(1)) if m else 0.333
            score = (
                vals["w_T"] * vals["S_T"]
                + vals["w_D"] * vals["S_D"]
                + vals["w_C"] * vals["S_C"]
            )
            return f"Patent_Similarity_MAR :[{score:.3f}]"

        # Appendix B: Feature extraction
        if prompt.startswith("Summarize the technical features"):
            body = prompt.split("Patent Document", 1)[-1]
            return f"Technical features summary extracted from patent text: {body[:280].strip()}"
        if prompt.startswith("Identify the application domains"):
            body = prompt.split("Patent Document", 1)[-1]
            return f"Application domains summary extracted from patent text: {body[:280].strip()}"
        if prompt.startswith("Determine the claim scope"):
            body = prompt.split("Patent Document", 1)[-1]
            return f"Claim scope legal boundaries summary extracted from patent claims: {body[:280].strip()}"

        # Appendix C: Aspect similarity scoring
        if prompt.startswith("Given the technical feature summaries"):
            a, b = self._extract_section(prompt, "Patent A Technical Feature Summary:", "Patent B Technical Feature Summary:")
            sim = min(0.98, max(0.05, 0.15 + 1.45 * self._jaccard(a, b)))
            return f"Score: {sim:.3f}, Reason: Lexical and methodological alignment indicates technical similarity of {sim:.3f}."
        if prompt.startswith("Given the application domain summaries"):
            a, b = self._extract_section(prompt, "Patent A Application Domain Summary:", "Patent B Application Domain Summary:")
            sim = min(0.98, max(0.05, 0.12 + 1.40 * self._jaccard(a, b)))
            return f"Score: {sim:.3f}, Reason: Shared industrial context and target problem overlap yields {sim:.3f}."
        if prompt.startswith("Given the claim scope summaries"):
            a, b = self._extract_section(prompt, "Patent A Claim Scope Summary:", "Patent B Claim Scope Summary:")
            sim = min(0.98, max(0.05, 0.10 + 1.35 * self._jaccard(a, b)))
            return f"Score: {sim:.3f}, Reason: Claim boundary and legal limitation comparison yields {sim:.3f}."

        # Appendix D.1: Domain Relationship
        if prompt.startswith("Given the IPC codes of Patent A and Patent B"):
            ipc_lines = re.findall(r"IPC Codes:\s*([^\n]+)", prompt)
            codes_a = {c.strip().upper() for c in ipc_lines[0].split(",") if c.strip()} if len(ipc_lines) >= 1 else set()
            codes_b = {c.strip().upper() for c in ipc_lines[1].split(",") if c.strip()} if len(ipc_lines) >= 2 else set()
            sub_a = {c[:4] for c in codes_a if len(c) >= 4}
            sub_b = {c[:4] for c in codes_b if len(c) >= 4}
            if codes_a and codes_a == codes_b:
                cat = "identical"
            elif codes_a and codes_b and (codes_a < codes_b or codes_b < codes_a):
                cat = "hierarchical"
            elif sub_a & sub_b:
                cat = "overlapping"
            else:
                cat = "distinct"
            return f"Category: {cat}, Explanation: IPC comparison ({sorted(codes_a)} vs {sorted(codes_b)}) indicates {cat} relationship."

        # Appendix D.2: Info Distribution
        if prompt.startswith("Given the similarity scores S_T, S_D, and S_C"):
            nums = [
                float(m.group(1))
                for m in re.finditer(r"S_[TDC]\):\s*([0-9.]+)", prompt)
            ]
            if len(nums) == 3:
                spread = max(nums) - min(nums)
                if spread <= 0.12:
                    pat = "uniform similarity"
                elif (max(nums) - sorted(nums)[1]) >= 0.15:
                    pat = "dimension dominance"
                else:
                    pat = "complementary dimensions"
            else:
                pat = "uniform similarity"
            return f"Pattern: {pat}, Justification: Aspect score dispersion indicates {pat}."

        # Appendix D.3: Dimension Relevance
        if prompt.startswith("Given the context of Patent A and Patent B"):
            if "Category: identical" in prompt:
                scores = (0.45, 0.25, 0.30)
            elif "Category: overlapping" in prompt:
                scores = (0.40, 0.35, 0.25)
            elif "Category: hierarchical" in prompt:
                scores = (0.35, 0.35, 0.30)
            else:
                scores = (0.35, 0.40, 0.25)
            return (
                f"Scores: [technical features: {scores[0]:.2f}, "
                f"application domains: {scores[1]:.2f}, "
                f"claim scope: {scores[2]:.2f}], "
                "Explanation: Relevance scores reflect the patent pair context and IPC relationship."
            )

        # Appendix D.4: Cross-validation
        if prompt.startswith("Given the dimension relevance scores (A_rel)"):
            return (
                "Metric: 0.85, Justification: Predicted relevance ordering aligns well "
                "with the empirical aspect similarity distribution."
            )

        # Appendix D.5: Weight Derivation
        if prompt.startswith("Given the domain relationship R_domain"):
            m_t = re.search(r"technical features:\s*([0-9.]+)", prompt)
            m_d = re.search(r"application domains:\s*([0-9.]+)", prompt)
            m_c = re.search(r"claim scope:\s*([0-9.]+)", prompt)
            wt = float(m_t.group(1)) if m_t else 0.40
            wd = float(m_d.group(1)) if m_d else 0.30
            wc = float(m_c.group(1)) if m_c else 0.30
            total = wt + wd + wc
            wt, wd, wc = wt / total, wd / total, wc / total
            return (
                f"Weights: [w_T: {wt:.3f}, w_D: {wd:.3f}, w_C: {wc:.3f}], "
                "Justification: Weights integrate domain relationship, score distribution, "
                "dimension relevance, and cross-validation consistency."
            )

        # Prompting baselines (I/O, Few-shot, CoT, ToT, CoD)
        if "Task:" in prompt:
            task_block = prompt.split("Task:", 1)[1]
            a, b = self._extract_section(task_block, "Patent A:", "Patent B:")
        else:
            a, b = self._extract_section(prompt, "Patent A:", "Patent B:")
        sim = min(0.95, max(0.05, 0.15 + 1.30 * self._jaccard(a, b)))
        return f"Reasoning: Compared technical concepts, applications, and claims.\nScore: {sim:.3f}"

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        del system_prompt, temperature, seed
        t0 = time.perf_counter()
        self.call_count += 1
        text = self.responder(prompt) if self.responder is not None else self._heuristic_reply(prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        p_tok = max(1, len(prompt.split()))
        c_tok = max(1, len(text.split()))
        return LLMResponse(
            text=text,
            model=self.config.model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=latency_ms,
            finish_reason="stop",
        )


def create_llm_client(config: LLMConfig) -> BaseLLMClient:
    """Factory that instantiates the requested LLM provider client."""
    provider = config.provider.lower().strip()
    if provider in {"openai", "openai_compatible", "groq", "vllm", "together", "openrouter"}:
        return OpenAICompatibleClient(config)
    if provider == "anthropic":
        return AnthropicClient(config)
    if provider == "mock":
        return MockLLMClient(config)
    raise ValueError(
        f"Unsupported LLM provider '{config.provider}'. "
        "Choose one of: openai, openai_compatible, anthropic, mock."
    )
