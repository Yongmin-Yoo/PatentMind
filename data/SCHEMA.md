# Dataset Schema

> **Availability Note:** The full 500-pair **PatentSimBench** benchmark dataset is not bundled in this repository yet and will be added separately when available. In the meantime, `data/sample_pairs.jsonl` provides three clearly labeled **synthetic illustrative pairs** (`synthetic_demo: true`) so you can verify installation, inspect MARG reasoning traces, and run tests immediately.

## Expected Input Format (JSONL)

Each line in a `.jsonl` dataset file represents one patent pair conforming to Section 3.1 and Section 3.3.1 ($C_{\text{pair}} = \{t, a, c, \text{IPC}\}_{A,B}$):

```json
{
  "pair_id": "pair_0001",
  "patent_a": {
    "patent_id": "US0000000A",
    "title": "Title of Patent A",
    "abstract": "Abstract text of Patent A...",
    "claims": "1. A method comprising...",
    "ipc_codes": ["G06N3/04", "G06F17/16"]
  },
  "patent_b": {
    "patent_id": "US0000001A",
    "title": "Title of Patent B",
    "abstract": "Abstract text of Patent B...",
    "claims": "1. A computing system comprising...",
    "ipc_codes": ["G06N3/04", "G06F17/16"]
  },
  "likert_score": 5.0,
  "ground_truth": 1.0,
  "annotator_scores": [5, 5, 5, 5],
  "rationale": "Optional expert rationale supporting the similarity score."
}
```

### Field Notes

| Field | Required | Type | Description |
| --- | --- | --- | --- |
| `pair_id` | Yes | `string` | Unique identifier for the patent pair. |
| `patent_a`, `patent_b` | Yes | `object` | Patent objects containing `title`, `abstract`, `claims`, and `ipc_codes` (list of IPC strings or semicolon-separated string). `patent_id` is optional and defaults to `{pair_id}_A` / `{pair_id}_B`. |
| `ground_truth` | Optional | `float` in `[0, 1]` | Normalized target similarity score. Required only for evaluation metrics and regression baselines. |
| `likert_score` | Optional | `float` in `[1, 5]` | Raw 5-point Likert score from PatentSimBench. If `ground_truth` is omitted, `io_utils` converts `likert_score` to `[0, 1]` using `(likert_score - 1.0) / 4.0`. |
| `annotator_scores` | Optional | `list[int]` | Individual expert ratings (1 to 5) used to compute Fleiss' Kappa and Cronbach's Alpha (Table 1). |
| `rationale` | Optional | `string` | Optional expert annotation rationale. |

## Expected Input Format (CSV)

Flat `.csv` files are also supported with the following columns:

- `pair_id`
- `patent_a_id`, `patent_a_title`, `patent_a_abstract`, `patent_a_claims`, `patent_a_ipc_codes` (semicolon-separated, e.g., `G06N3/04;G06F17/16`)
- `patent_b_id`, `patent_b_title`, `patent_b_abstract`, `patent_b_claims`, `patent_b_ipc_codes`
- Optional: `ground_truth` (`[0, 1]`), `likert_score` (`[1, 5]`), `rationale`

## Rating Scale Summary (Appendix F.2)

| Likert Score | Normalized `[0, 1]` | Level | Description |
| --- | --- | --- | --- |
| 1 | 0.00 | Very Low | Fundamentally different inventions |
| 2 | 0.25 | Low | Similar elements with substantial differences |
| 3 | 0.50 | Medium | Partial overlap in key dimensions |
| 4 | 0.75 | High | Substantial similarity in core technology |
| 5 | 1.00 | Very High | Nearly identical inventions |
