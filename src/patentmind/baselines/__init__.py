"""Prompting, embedding, and regression baselines from Section 5 of PatentMind."""

from patentmind.baselines.prompting import VALID_PROMPTING_STRATEGIES, PromptingBaselineRunner
from patentmind.baselines.regression import evaluate_regression_baselines

__all__ = [
    "PromptingBaselineRunner",
    "VALID_PROMPTING_STRATEGIES",
    "evaluate_regression_baselines",
]
