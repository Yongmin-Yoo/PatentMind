<div align="center">

# PatentMind: A Multi-Aspect Reasoning Graph for Patent Similarity Evaluation

[![ACL 2026 Findings](https://img.shields.io/badge/ACL%202026-Findings-4B55D6?style=for-the-badge)](https://aclanthology.org/2026.findings-acl.735/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-E03E2D?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://aclanthology.org/2026.findings-acl.735.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2505.19347-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.19347)
[![DOI](https://img.shields.io/badge/DOI-10.18653%2Fv1%2F2026.findings--acl.735-007EC6?style=for-the-badge)](https://doi.org/10.18653/v1/2026.findings-acl.735)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-555555?style=for-the-badge)](LICENSE)

<br>

**Accepted to Findings of the Association for Computational Linguistics: ACL 2026**
<br>
<sub>San Diego, California, United States · July 2–7, 2026 · Pages 14947–14964</sub>

<br>

**PatentMind** is a training-free patent similarity evaluation framework built on a **Multi-Aspect Reasoning Graph (MARG)**. Rather than compressing patent documents into opaque dense vectors, it decomposes patents into **technical features**, **application domains**, and **claim scopes**, scores each aspect independently, and synthesizes them through a context-aware dynamic weighting DAG that emulates expert patent examination (USPTO MPEP §2141).

[**Yongmin Yoo**](https://yongmin-yoo.github.io/), **Qiongkai Xu**, **Longbing Cao**
<br>
<sub>Frontier AI Research Centre, School of Computing, Macquarie University</sub>

<br>

[**ACL Anthology**](https://aclanthology.org/2026.findings-acl.735/)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**PDF**](https://aclanthology.org/2026.findings-acl.735.pdf)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**arXiv**](https://arxiv.org/abs/2505.19347)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Architecture**](#architecture)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Quick Start**](#quick-start)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Main Results**](#main-results)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Dataset Schema**](data/SCHEMA.md)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Citation**](#citation)

</div>

---

## Why PatentMind?

Patent similarity assessment spans technical mechanisms, industrial contexts, and legal claim boundaries. Single-vector embeddings obscure these distinctions, while direct single-pass LLM prompting struggles to balance competing dimensions across technical domains. PatentMind models expert deliberation explicitly as a modular, inspectable reasoning graph.

<table>
<tr>
<td width="25%" align="center">
<strong>Multi-aspect MARG</strong><br>
<sub>Explicit decomposition into Technical, Domain, and Claim Scope</sub>
</td>
<td width="25%" align="center">
<strong>Dynamic weighting DAG</strong><br>
<sub>Five-stage context-aware reasoning over IPC codes and aspect scores</sub>
</td>
<td width="25%" align="center">
<strong>Training-free design</strong><br>
<sub>Model-agnostic across GPT-4o-mini, Claude, Llama, DeepSeek, and Qwen</sub>
</td>
<td width="25%" align="center">
<strong>Interpretable traces</strong><br>
<sub>Lossless JSONL logs of aspect rationales, weights, and justifications</sub>
</td>
</tr>
</table>

> [!IMPORTANT]
> **Dataset and Model Weights Availability:**
> - **Model weights:** PatentMind is completely **training-free** and requires no custom model weights. It runs via OpenAI (`gpt-4o-mini` default), Anthropic, or any OpenAI-compatible server (Groq, vLLM, Together, OpenRouter). Optional embedding baselines load public Hugging Face checkpoints by identifier when invoked.
> - **PatentSimBench dataset:** The 500-pair expert-annotated benchmark file is not bundled in this repository yet and will be added separately when available. See [`data/SCHEMA.md`](data/SCHEMA.md) for the exact input specification and [`data/sample_pairs.jsonl`](data/sample_pairs.jsonl) for three clearly labeled synthetic illustrative pairs (`synthetic_demo: true`) for verifying installation and inspecting MARG outputs.

---

## Architecture

PatentMind formalizes patent similarity evaluation as a directed acyclic graph $G = (V, E)$ over four stages (Sections 3.1 to 3.4, Figures 2 and 3, Appendices B to E):

```mermaid
flowchart LR
    Pair["Patent Pair C_pair (Title, Abstract, Claims, IPC)"]

    subgraph S1["1. Feature Extraction (Appendix B)"]
        T["Technical Features: T(P_A), T(P_B)"]
        D["Application Domains: D(P_A), D(P_B)"]
        C["Claim Scope: C(P_A), C(P_B)"]
    end

    subgraph S2["2. Aspect Similarity (Appendix C)"]
        ST["S_T in [0, 1]"]
        SD["S_D in [0, 1]"]
        SC["S_C in [0, 1]"]
    end

    subgraph S3["3. Dynamic Weighting DAG (Appendix D)"]
        Rdom["f_rel -> R_domain (IPC Relationship)"]
        Dinf["f_dist -> D_info (Score Pattern)"]
        Arel["f_assess -> A_rel (Dimension Relevance)"]
        Vcr["f_valid -> V_cross (Cross-Validation)"]
        Fint["f_integrate -> w_T, w_D, w_C, J"]
    end

    Final["4. Final Score (Eq. 3): S_overall = w_T*S_T + w_D*S_D + w_C*S_C"]

    Pair --> T & D & C
    T --> ST
    D --> SD
    C --> SC

    Pair --> Rdom
    Rdom --> Arel
    Pair --> Arel
    ST & SD & SC --> Dinf
    Arel & Dinf --> Vcr
    Rdom & Dinf & Arel & Vcr --> Fint

    ST & SD & SC --> Final
    Fint --> Final
```

### Core stages at a glance

| Stage | Module | Paper Reference | Output |
|:--|:--|:--|:--|
| **1. Multi-Dimensional Extraction** | [`PatentMindMARG.extract_features`](src/patentmind/marg.py) | Section 3.1, Appendix B | $T(P), D(P), C(P)$ |
| **2. Dimension-wise Similarity** | [`PatentMindMARG.compute_aspect_similarities`](src/patentmind/marg.py) | Section 3.2, Appendix C | $S_T, S_D, S_C \in [0, 1]$ with rationales |
| **3. Dynamic Weighting DAG** | [`PatentMindMARG.run_dynamic_weighting`](src/patentmind/marg.py) | Section 3.3, Appendix D | $R_{\text{domain}}, D_{\text{info}}, A_{\text{rel}}, V_{\text{cross}}, (w_T, w_D, w_C, J)$ |
| **4. Weighted Integration** | [`compute_ablation_score`](src/patentmind/marg.py) | Section 3.4 (Eq. 3), Appendix E | $S_{\text{overall}} = w_T S_T + w_D S_D + w_C S_C$ |

---

## Quick start

### Installation

Python 3.10+ is required.

~~~bash
git clone https://github.com/Yongmin-Yoo/PatentMind.git
cd PatentMind
pip install -e .
~~~

Optional extras:

~~~bash
# Anthropic Claude backbones
pip install -e ".[anthropic]"

# Embedding baselines (Word2Vec, BERT, BERT-for-Patent, SciBERT, Patent-GPT-J)
pip install -e ".[baselines]"

# Unit and integration test suite
pip install -e ".[dev]"
~~~

Configure your API key in `.env` or your shell environment (see [`.env.example`](.env.example)):

~~~bash
export OPENAI_API_KEY="sk-..."
~~~

### 1. Offline smoke demo (no API key required)

Run the full MARG DAG on [`data/sample_pairs.jsonl`](data/sample_pairs.jsonl) using the deterministic offline `mock` provider to inspect aspect scores, dynamic weights, and justifications:

~~~bash
patentmind demo --provider mock
~~~

### 2. Evaluate patent pairs with GPT-4o-mini (paper default)

Uses Section 5 hyperparameters (`gpt-4o-mini`, `temperature=0.2`, `top_p=1.0`) from [`configs/default.yaml`](configs/default.yaml):

~~~bash
patentmind evaluate \
  --config configs/default.yaml \
  --input data/sample_pairs.jsonl \
  --output outputs/marg_gpt4o_mini.jsonl
~~~

### 3. Python API

~~~python
from patentmind import (
    LLMConfig,
    MARGConfig,
    PatentDocument,
    PatentMindMARG,
    PatentPair,
    create_llm_client,
)

pair = PatentPair(
    pair_id="pair_001",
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
~~~

### Similarity rating scale (Appendix F.2)

| Likert Score | Normalized `[0, 1]` | Level | Description |
|:--:|:--:|:--|:--|
| `1` | `0.00` | Very Low | Fundamentally different inventions |
| `2` | `0.25` | Low | Similar elements with substantial differences |
| `3` | `0.50` | Medium | Partial overlap in key dimensions |
| `4` | `0.75` | High | Substantial similarity in core technology |
| `5` | `1.00` | Very High | Nearly identical inventions |

> [!NOTE]
> [`io_utils.load_patent_pairs`](src/patentmind/io_utils.py) automatically converts raw 5-point `likert_score` annotations into `[0, 1]` via `(likert_score - 1.0) / 4.0` when `ground_truth` is not explicitly provided.

---

## Main results

All headline figures below are published results from **Findings of ACL 2026** evaluated on the 500-pair **PatentSimBench** benchmark (`temperature=0.2`, `top_p=1.0`; five random seeds yield Pearson standard deviation $\sigma < 0.001$).

<table>
<tr>
<td width="25%" align="center">
<strong>Pearson Correlation</strong><br>
<code>r = 0.938</code><br>
<sub>PatentMind (GPT-4o-mini)</sub>
</td>
<td width="25%" align="center">
<strong>Spearman Correlation</strong><br>
<code>ρ = 0.923</code><br>
<sub>PatentMind (GPT-4o-mini)</sub>
</td>
<td width="25%" align="center">
<strong>Prediction Error</strong><br>
<code>MAE 0.092 / MSE 0.113</code><br>
<sub>Lowest across all baselines</sub>
</td>
<td width="25%" align="center">
<strong>Cost & Latency</strong><br>
<code>~$0.003 / pair</code><br>
<sub>20–30s vs. &gt;60 min expert</sub>
</td>
</tr>
</table>

### Comparison with embedding and patent-specific models (Table 2)

| Model | Pearson ($r$) ↑ | Spearman ($\rho$) ↑ | MSE ↓ | MAE ↓ |
|:--|--:|--:|--:|--:|
| Word2Vec | 0.761 | 0.819 | 0.145 | 0.319 |
| BERT | 0.835 | 0.819 | 0.228 | 0.381 |
| BERT-for-Patent | 0.762 | 0.754 | 0.115 | 0.283 |
| SciBERT | 0.766 | 0.798 | 0.194 | 0.381 |
| Patent-GPT-J | 0.892 | 0.883 | 0.124 | 0.178 |
| **PatentMind (Ours)** | **0.938** | **0.923** | **0.113** | **0.092** |

### Comparison with prompting strategies on GPT-4o-mini (Table 3)

| Prompting Strategy | Pearson ($r$) ↑ | Spearman ($\rho$) ↑ |
|:--|--:|--:|
| I/O Prompting | 0.702 | 0.672 |
| Few-shot Prompting (3-shot) | 0.891 | 0.897 |
| Chain-of-Thought (CoT) | 0.866 | 0.870 |
| Self-Consistency w/ CoT | 0.887 | 0.881 |
| Tree-of-Thought (ToT) | 0.745 | 0.654 |
| Chain-of-Draft (CoD) | 0.834 | 0.835 |
| **PatentMind (Ours)** | **0.938** | **0.923** |

<details>
<summary><strong>Cross-LLM Robustness, Regression Baselines, Efficiency, and Ablation Tables (Tables 4–7)</strong></summary>

<br>

#### Cross-LLM backbone comparison (Table 4)

| Backbone LLM | Pearson ($r$) ↑ | Spearman ($\rho$) ↑ |
|:--|--:|--:|
| Claude-3.5-Sonnet | 0.931 | **0.928** |
| Llama-3.3-70B-Versatile-128k | 0.922 | 0.911 |
| Deepseek-r1-distill-llama-70b | 0.914 | 0.907 |
| Qwen-QwQ-32B-Preview | 0.910 | 0.893 |
| **GPT-4o-mini (Default)** | **0.938** | 0.923 |

#### Dynamic weighting vs. supervised regression baselines (Table 5)

| Weighting Method | Pearson ($r$) ↑ | Spearman ($\rho$) ↑ | RMSE ↓ | MAE ↓ |
|:--|--:|--:|--:|--:|
| Linear Regression | 0.920 | 0.897 | 0.122 | 0.095 |
| Lasso Regression | 0.918 | 0.901 | 0.127 | 0.104 |
| SVM | 0.919 | 0.895 | 0.125 | 0.102 |
| Tree Boosting | 0.909 | 0.886 | 0.129 | 0.097 |
| MLP Regressor (2-layer) | 0.921 | 0.896 | 0.121 | 0.095 |
| Bayesian Ridge Regression | 0.920 | 0.897 | 0.122 | 0.096 |
| **PatentMind (Dynamic)** | **0.938** | **0.923** | **0.113** | **0.092** |

#### Efficiency and cost comparison (Table 6)

| Method | Latency | Cost / Pair |
|:--|--:|--:|
| Embedding (SciBERT) | `< 0.1s` | `≈ $0.000` |
| **PatentMind (Ours)** | `20-30s` | `≈ $0.003` |
| Human Expert | `> 60 min` | `> $100.0` |

#### Ablation studies (Table 7)

| Model Variant | Pearson ($r$) ↑ | Spearman ($\rho$) ↑ | Avg. Drop (%) ↓ |
|:--|--:|--:|--:|
| **PatentMind Full** | **0.938** | **0.923** | -- |
| Equal Weighting | 0.904 | 0.890 | 3.35 |
| w/o Claim Scope Dimension | 0.912 | 0.906 | 2.15 |
| w/o Technical Dimension | 0.901 | 0.898 | 3.10 |
| w/o Application Dimension | 0.903 | 0.894 | 3.20 |
| Claim Scope Dimension Only | 0.903 | 0.905 | 2.65 |
| Technical Dimension Only | 0.908 | 0.912 | 2.05 |
| Application Dimension Only | 0.865 | 0.848 | 7.40 |

</details>

---

## Reproducing experiments

Every MARG run writes lossless JSONL traces containing extracted summaries, dimension scores (`S_T`, `S_D`, `S_C`), DAG intermediates (`R_domain`, `D_info`, `A_rel`, `V_cross`), derived weights (`w_T`, `w_D`, `w_C`), textual justifications, token counts, latencies, and raw LLM responses. All ablations, regression baselines, and Section 7 error analyses run purely offline over saved JSONL traces with **zero extra API calls**.

### Multi-backbone evaluation (Table 4)

~~~bash
# OpenAI-compatible inference (e.g., Groq for Llama-3.3-70B, DeepSeek-R1-Distill, Qwen-QwQ)
patentmind evaluate \
  --provider openai_compatible \
  --base-url https://api.groq.com/openai/v1 \
  --model llama-3.3-70b-versatile \
  --input path/to/dataset.jsonl \
  --output outputs/marg_llama70b.jsonl

# Anthropic Claude
patentmind evaluate \
  --provider anthropic \
  --model claude-3-5-sonnet-20241022 \
  --input path/to/dataset.jsonl \
  --output outputs/marg_claude.jsonl
~~~

### Prompting and embedding baselines (Tables 2 and 3)

~~~bash
# Prompting baselines: io | few_shot | cot | self_consistency | tot | cod
patentmind baseline --strategy cot --provider openai --model gpt-4o-mini \
  --input path/to/dataset.jsonl --output outputs/cot.jsonl

# Embedding baselines: word2vec | bert | bert_for_patent | scibert | patent_gpt_j
patentmind baseline --strategy scibert \
  --input path/to/dataset.jsonl --output outputs/scibert.jsonl
~~~

### Offline ablations, regression weighting, and error analysis (Tables 5, 7, 9)

~~~bash
# Table 7: All 8 ablation variants (zero extra API calls)
patentmind ablate --predictions outputs/marg_gpt4o_mini.jsonl --output outputs/ablations.json

# Table 5: 6 K-fold CV regression weighting baselines (zero extra API calls)
patentmind regress --predictions outputs/marg_gpt4o_mini.jsonl --folds 5 --output outputs/regression.json

# Section 7 & Table 9: Residual statistics, IPC-level breakdown, and Top-K high-error cases
patentmind analyze --predictions outputs/marg_gpt4o_mini.jsonl --ipc-level subclass --top-k 50 \
  --output outputs/error_analysis.json
~~~

Standalone scripts under [`scripts/`](scripts/) (`run_patentmind.py`, `run_baselines.py`, `run_ablations.py`, `run_regression_baselines.py`, `analyze_errors.py`) provide the same entry points without installing the console script.

### Running the verification suite

~~~bash
pytest -v
~~~

---

## Repository structure

~~~text
PatentMind/
├── configs/
│   └── default.yaml                      Paper default hyperparameters (Section 5)
├── data/
│   ├── SCHEMA.md                         PatentSimBench and custom pair specification
│   └── sample_pairs.jsonl                3 synthetic illustrative demo pairs
├── scripts/
│   ├── run_patentmind.py                 MARG evaluation entry point
│   ├── run_baselines.py                  Prompting and embedding baselines
│   ├── run_ablations.py                  Zero-API Table 7 ablation runner
│   ├── run_regression_baselines.py       Zero-API Table 5 K-fold regression runner
│   └── analyze_errors.py                 Section 7 residual, IPC, and Top-K analysis
├── src/patentmind/
│   ├── schemas.py                        Typed patent, DAG trace, and result dataclasses
│   ├── prompts.py                        Verbatim prompts from Appendices B, C, D, E, G
│   ├── parsers.py                        Structured-output parsers with normalization
│   ├── llm_client.py                     OpenAI, OpenAI-compatible, Anthropic, Mock clients
│   ├── marg.py                           Core MARG engine and parallel DAG executor
│   ├── io_utils.py                       JSONL/CSV loaders and Likert-to-[0,1] scaling
│   ├── metrics.py                        Pearson, Spearman, Fleiss' Kappa, Cronbach's Alpha, error analysis
│   ├── cli.py                            Unified CLI entry point (`patentmind`)
│   └── baselines/
│       ├── prompting.py                  I/O, 3-shot, CoT, Self-Consistency, ToT, CoD
│       ├── embeddings.py                 Word2Vec, BERT, BERT-for-Patent, SciBERT, Patent-GPT-J
│       └── regression.py                 Linear, Lasso, SVR, GBDT, 2-layer MLP, Bayesian Ridge
├── tests/                                25 offline unit and integration tests
├── LICENSE                               MIT License
├── pyproject.toml                        Package metadata and optional dependency groups
└── requirements.txt                      Core runtime dependencies
~~~

Notable modules:

- [`src/patentmind/marg.py`](src/patentmind/marg.py): parallelized Multi-Aspect Reasoning Graph engine and per-patent feature caching
- [`src/patentmind/prompts.py`](src/patentmind/prompts.py): verbatim prompt templates matching Appendices B through E and G
- [`src/patentmind/parsers.py`](src/patentmind/parsers.py): regex parsers with unit-interval clamping and simplex weight normalization
- [`src/patentmind/metrics.py`](src/patentmind/metrics.py): correlation metrics, inter-annotator agreement, offline ablations, and IPC error breakdowns
- [`data/SCHEMA.md`](data/SCHEMA.md): JSONL and CSV schema specification for plugging in PatentSimBench or custom USPTO patent pairs

---

## Limitations and scope

- **Re-ranking focus:** PatentMind is designed as a high-precision re-ranking and decision-support module applied after lightweight first-stage retrieval (e.g., BM25 or bi-encoders), rather than brute-force corpus-wide search.
- **Domain terminology gaps:** Specialized vocabularies in areas such as metallurgy (`C22B`) and biotechnology (`C12N`) can exhibit higher prediction errors when synonyms are underrepresented in the underlying LLM (Section 7.2).
- **Jurisdictional scope:** Paper experiments focus on English-language USPTO patents. PatentMind should be used as a supplementary analytical tool rather than the sole basis for legal decisions.

---

## Paper

This repository is the official code release for:

> **PatentMind: A Multi-Aspect Reasoning Graph for Patent Similarity Evaluation**
> Yongmin Yoo, Qiongkai Xu, and Longbing Cao.
> *Findings of the Association for Computational Linguistics: ACL 2026*, pages 14947–14964, San Diego, California, United States, July 2026.

| Resource | Link / Identifier |
|:--|:--|
| **Venue** | Findings of the Association for Computational Linguistics: ACL 2026 |
| **ACL Anthology** | [https://aclanthology.org/2026.findings-acl.735/](https://aclanthology.org/2026.findings-acl.735/) |
| **Paper PDF** | [https://aclanthology.org/2026.findings-acl.735.pdf](https://aclanthology.org/2026.findings-acl.735.pdf) |
| **DOI** | [`10.18653/v1/2026.findings-acl.735`](https://doi.org/10.18653/v1/2026.findings-acl.735) |
| **arXiv Preprint** | [https://arxiv.org/abs/2505.19347](https://arxiv.org/abs/2505.19347) |
| **ISBN** | `979-8-89176-395-1` |

---

## Citation

If you use this codebase or reference PatentMind in your work, please cite the official ACL Anthology entry:

~~~bibtex
@inproceedings{yoo-etal-2026-patentmind,
    title = "{P}atent{M}ind: A Multi-Aspect Reasoning Graph for Patent Similarity Evaluation",
    author = "Yoo, Yongmin  and
      Xu, Qiongkai  and
      Cao, Longbing",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.735/",
    doi = "10.18653/v1/2026.findings-acl.735",
    pages = "14947--14964",
    ISBN = "979-8-89176-395-1"
}
~~~

---

## License

This repository is released under the [MIT License](LICENSE).

<div align="center">

**PatentMind · Multi-Aspect Reasoning Graph for Patent Similarity Evaluation**

[ACL Anthology](https://aclanthology.org/2026.findings-acl.735/)
&nbsp;•&nbsp;
[PDF](https://aclanthology.org/2026.findings-acl.735.pdf)
&nbsp;•&nbsp;
[arXiv](https://arxiv.org/abs/2505.19347)
&nbsp;•&nbsp;
[Dataset Schema](data/SCHEMA.md)
&nbsp;•&nbsp;
[MIT License](LICENSE)

</div>
