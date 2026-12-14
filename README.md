# PatentMind: A Multi-Aspect Reasoning Graph for Patent Similarity Evaluation

Official code implementation of **PatentMind**, published in *Findings of the Association for Computational Linguistics: ACL 2026* (pages 14947–14964).

**Authors:** Yongmin Yoo, Qiongkai Xu, Longbing Cao
**Affiliation:** Frontier AI Research Centre, School of Computing, Macquarie University

## Overview

PatentMind evaluates patent similarity through a training-free **Multi-Aspect Reasoning Graph (MARG)** over Large Language Models. Rather than compressing patent documents into opaque dense vectors, PatentMind emulates expert patent examination (USPTO MPEP §2141) in four stages:

1. **Multi-Dimensional Feature Extraction (Section 3.1, Appendix B):** Extracts structured summaries for Technical Features $T(P)$, Application Domains $D(P)$, and Claim Scope $C(P)$ from each patent's title, abstract, and claims.
2. **Dimension-wise Similarity Computation (Section 3.2, Appendix C):** Independently evaluates aspect similarity scores $S_T, S_D, S_C \in [0, 1]$ with textual justifications.
3. **Context-Aware Dynamic Weighting DAG (Section 3.3, Figure 3, Appendix D):** Executes five interdependent reasoning nodes over $C_{\text{pair}} = \{t, a, c, \text{IPC}\}_{A,B}$ and $(S_T, S_D, S_C)$:
   - Domain Relationship Analysis ($f_{\text{rel}} \to R_{\text{domain}}$)
   - Information Distribution Analysis ($f_{\text{dist}} \to D_{\text{info}}$)
   - Dimension Relevance Assessment ($f_{\text{assess}} \to A_{\text{rel}}$)
   - Cross-Validation Reasoning ($f_{\text{valid}} \to V_{\text{cross}} \in [0, 1]$)
   - Weight Derivation and Justification ($f_{\text{integrate}} \to w_T, w_D, w_C, J$ with $w_T + w_D + w_C = 1$)
4. **Final Similarity Calculation (Section 3.4, Eq. 3, Appendix E):** Computes the interpretable overall score:

$$S_{\text{overall}} = w_T \times S_T + w_D \times S_D + w_C \times S_C$$

## Repository Status (Dataset and Model Weights)

- **Model Weights:** PatentMind is completely **training-free** and requires no custom model weights. It supports OpenAI (`gpt-4o-mini` by default), Anthropic (`claude-3-5-sonnet-*`), and any OpenAI-compatible inference server (Groq, Together, vLLM, OpenRouter). Optional embedding baselines load public HuggingFace checkpoints by name when invoked.
- **Dataset (`PatentSimBench`):** The 500-pair expert-annotated PatentSimBench file is not bundled in this repository yet and will be released separately when available. In the meantime, [data/SCHEMA.md](data/SCHEMA.md) defines the exact JSONL/CSV input format, and [data/sample_pairs.jsonl](data/sample_pairs.jsonl) provides three clearly labeled synthetic illustrative pairs (`synthetic_demo: true`) for verifying installation and inspecting MARG traces.

## Installation

Python 3.10+ is required.

```bash
git clone https://github.com/Yongmin-Yoo/PatentMind.git
cd PatentMind
pip install -e .
```

Optional extras:

```bash
# For Anthropic Claude backbones
pip install -e ".[anthropic]"

# For embedding baselines (Word2Vec, BERT, BERT-for-Patent, SciBERT, Patent-GPT-J)
pip install -e ".[baselines]"

# For running the unit test suite
pip install -e ".[dev]"
```

Set your API key in `.env` or your shell environment (see `.env.example`):

```bash
export OPENAI_API_KEY="sk-..."
```

## Quickstart

### 1. Offline Smoke Demo (No API Key Required)

Run the full MARG DAG on `data/sample_pairs.jsonl` using the deterministic offline `mock` provider to inspect output formatting and reasoning traces:

```bash
patentmind demo --provider mock
```

### 2. Evaluate Patent Pairs with GPT-4o-mini (Paper Default)

Matches Section 5 hyperparameters (`gpt-4o-mini`, `temperature=0.2`, `top_p=1.0`):

```bash
patentmind evaluate \
  --config configs/default.yaml \
  --input data/sample_pairs.jsonl \
  --output outputs/marg_gpt4o_mini.jsonl
```

Or run with any OpenAI-compatible server (e.g., Groq for Llama-3.3-70B, DeepSeek-R1-Distill-Llama-70B, Qwen-QwQ-32B):

```bash
patentmind evaluate \
  --provider openai_compatible \
  --base-url https://api.groq.com/openai/v1 \
  --model llama-3.3-70b-versatile \
  --input path/to/your_pairs.jsonl \
  --output outputs/marg_llama70b.jsonl
```

### 3. Python API Usage

```python
from patentmind import (
    LLMConfig,
    MARGConfig,
    PatentDocument,
    PatentMindMARG,
    PatentPair,
    create_llm_client,
)

pair = PatentPair(
    pair_id="example_01",
    patent_a=PatentDocument(
        patent_id="US-A",
        title="Matrix Decomposition Accelerator for Mobile Neural Network Inference",
        abstract="...",
        claims="1. A method comprising...",
        ipc_codes=["G06N3/063", "G06F17/16"],
    ),
    patent_b=PatentDocument(
        patent_id="US-B",
        title="Low-Rank Matrix Factorization Engine for Mobile Deep Learning",
        abstract="...",
        claims="1. A method comprising...",
        ipc_codes=["G06N3/063", "G06F17/16"],
    ),
)

client = create_llm_client(LLMConfig(provider="openai", model="gpt-4o-mini", temperature=0.2))
engine = PatentMindMARG(client, MARGConfig(parallel_steps=True))
result = engine.evaluate_pair(pair)

print(f"Final score: {result.final_score:.3f}")
print(f"Aspect scores: S_T={result.similarity_technical.score:.3f}, "
      f"S_D={result.similarity_domain.score:.3f}, S_C={result.similarity_claim.score:.3f}")
print(f"Weights: {result.weights_tuple()}")
print(f"Justification: {result.dynamic_weighting.dynamic_weights.justification}")
```

## Reproducing Paper Baselines, Ablations, and Error Analysis

Every MARG run writes full lossless per-pair traces (`S_T`, `S_D`, `S_C`, `R_domain`, `D_info`, `A_rel`, `V_cross`, `w_T`, `w_D`, `w_C`, justifications, token counts, latency, and raw LLM outputs) to JSONL. This enables zero-API offline evaluation of ablations, regression baselines, and error breakdowns.

### Prompting & Embedding Baselines (Tables 2 and 3, Appendix G)

```bash
# Prompting baselines: io | few_shot | cot | self_consistency | tot | cod
patentmind baseline --strategy cot --provider openai --model gpt-4o-mini \
  --input path/to/dataset.jsonl --output outputs/cot.jsonl

# Embedding baselines: word2vec | bert | bert_for_patent | scibert | patent_gpt_j
patentmind baseline --strategy scibert \
  --input path/to/dataset.jsonl --output outputs/scibert.jsonl
```

### Ablation Study (Section 6.1, Table 7)

Recomputes all 8 ablation variants (`full`, `equal_weight`, `wo_claim`, `wo_technical`, `wo_domain`, `claim_only`, `technical_only`, `domain_only`) directly from saved MARG JSONL logs without extra API calls:

```bash
patentmind ablate --predictions outputs/marg_gpt4o_mini.jsonl --output outputs/ablations.json
```

### Regression Weighting Baselines (Section 5.4, Table 5)

Runs K-fold cross-validation across Linear Regression, Lasso, SVM (RBF SVR), Tree Boosting, 2-layer MLP Regressor, and Bayesian Ridge over MARG aspect scores `(S_T, S_D, S_C)`:

```bash
patentmind regress --predictions outputs/marg_gpt4o_mini.jsonl --folds 5 --output outputs/regression.json
```

### Residual, IPC-Level, and Top-K Error Analysis (Section 7, Table 9)

```bash
patentmind analyze --predictions outputs/marg_gpt4o_mini.jsonl --ipc-level subclass --top-k 50 \
  --output outputs/error_analysis.json
```

Standalone scripts under `scripts/` (`run_patentmind.py`, `run_baselines.py`, `run_ablations.py`, `run_regression_baselines.py`, `analyze_errors.py`) expose the same functionality without installing the console entry point.

## Project Structure

```text
PatentMind/
├── configs/default.yaml              # Paper default hyperparameters (Section 5)
├── data/
│   ├── SCHEMA.md                     # PatentSimBench & custom input specification
│   └── sample_pairs.jsonl            # 3 synthetic illustrative demo pairs
├── scripts/                          # Standalone CLI wrapper scripts
├── src/patentmind/
│   ├── schemas.py                    # Typed patent, trace, and result dataclasses
│   ├── prompts.py                    # Verbatim prompts (Appendices B, C, D, E, G)
│   ├── parsers.py                    # Structured-output parsers with normalization
│   ├── llm_client.py                 # OpenAI, OpenAI-compatible, Anthropic, Mock clients
│   ├── marg.py                       # Core MARG engine & DAG executor (Section 3)
│   ├── io_utils.py                   # JSONL/CSV loading & Likert-to-[0,1] scaling
│   ├── metrics.py                    # Pearson, Spearman, MSE/MAE, Fleiss' Kappa, Cronbach's Alpha, error analysis
│   ├── cli.py                        # Unified CLI entry point
│   └── baselines/
│       ├── prompting.py              # I/O, 3-shot, CoT, Self-Consistency, ToT, CoD
│       ├── embeddings.py             # Word2Vec, BERT, BERT-for-Patent, SciBERT, Patent-GPT-J
│       └── regression.py             # 6 K-fold CV regression baselines (Table 5)
└── tests/                            # Offline unit & integration test suite
```

## Running Tests

```bash
pytest -v
```

## Citation

If you find this code or paper useful in your research, please cite:

```bibtex
@inproceedings{yoo-etal-2026-patentmind,
  title     = {{PatentMind}: A Multi-Aspect Reasoning Graph for Patent Similarity Evaluation},
  author    = {Yoo, Yongmin and Xu, Qiongkai and Cao, Longbing},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  month     = jul,
  year      = {2026},
  pages     = {14947--14964},
  publisher = {Association for Computational Linguistics}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
