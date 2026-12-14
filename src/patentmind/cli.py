"""Command-line interface for PatentMind (ACL 2026 Findings)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from patentmind.baselines.embeddings import (
    EMBEDDING_PRESETS,
    evaluate_transformer_embedding_baseline,
    evaluate_word2vec_baseline,
)
from patentmind.baselines.prompting import VALID_PROMPTING_STRATEGIES, PromptingBaselineRunner
from patentmind.baselines.regression import evaluate_regression_baselines
from patentmind.io_utils import (
    load_jsonl,
    load_patent_pairs,
    load_yaml_config,
    save_json,
    save_jsonl,
)
from patentmind.llm_client import LLMConfig, create_llm_client
from patentmind.marg import VALID_ABLATIONS, MARGConfig, PatentMindMARG
from patentmind.metrics import (
    analyze_errors_by_ipc,
    compute_efficiency_summary,
    compute_similarity_metrics,
    extract_top_errors,
    summarize_ablations,
)


def _build_llm_config(args: argparse.Namespace, cfg: dict[str, Any]) -> LLMConfig:
    llm_cfg = cfg.get("llm", {})
    return LLMConfig(
        provider=args.provider or llm_cfg.get("provider", "openai"),
        model=args.model or llm_cfg.get("model", "gpt-4o-mini"),
        temperature=(
            args.temperature
            if args.temperature is not None
            else float(llm_cfg.get("temperature", 0.2))
        ),
        top_p=float(llm_cfg.get("top_p", 1.0)),
        max_tokens=int(llm_cfg.get("max_tokens", 1024)),
        seed=args.seed if args.seed is not None else llm_cfg.get("seed", 42),
        timeout=float(llm_cfg.get("timeout", 60.0)),
        max_retries=int(llm_cfg.get("max_retries", 3)),
        base_url=args.base_url or llm_cfg.get("base_url"),
    )


def _add_common_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider: openai, openai_compatible, anthropic, mock.",
    )
    parser.add_argument("--model", type=str, default=None, help="LLM model identifier (default: gpt-4o-mini).")
    parser.add_argument("--base-url", type=str, default=None, help="Custom OpenAI-compatible API base URL.")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (default: 0.2).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load_yaml_config(args.config) if args.config else {}
    eval_cfg = cfg.get("evaluation", {})
    marg_cfg_dict = cfg.get("marg", {})
    pricing_cfg = cfg.get("pricing", {})

    pairs = load_patent_pairs(
        args.input,
        likert_min=float(eval_cfg.get("likert_min", 1.0)),
        likert_max=float(eval_cfg.get("likert_max", 5.0)),
    )
    if args.limit is not None:
        pairs = pairs[: args.limit]

    llm_config = _build_llm_config(args, cfg)
    client = create_llm_client(llm_config)

    marg_config = MARGConfig(
        parallel_steps=(
            not args.sequential
            if args.sequential
            else bool(marg_cfg_dict.get("parallel_steps", True))
        ),
        max_workers=int(marg_cfg_dict.get("max_workers", 4)),
        use_llm_final_score=bool(
            args.llm_final_score or marg_cfg_dict.get("use_llm_final_score", False)
        ),
        cache_features=not args.no_cache and bool(marg_cfg_dict.get("cache_features", True)),
        ablation=args.ablation or marg_cfg_dict.get("ablation", "full"),
    )
    engine = PatentMindMARG(client, marg_config)
    results = engine.evaluate_dataset(pairs, show_progress=not args.quiet)

    out_path = Path(args.output)
    save_jsonl(results, out_path)

    summary: dict[str, Any] = {
        "model": llm_config.model,
        "provider": llm_config.provider,
        "ablation": marg_config.ablation,
        "n_evaluated": len(results),
        "efficiency": compute_efficiency_summary(
            results,
            input_per_1m_usd=float(pricing_cfg.get("input_per_1m_usd", 0.15)),
            output_per_1m_usd=float(pricing_cfg.get("output_per_1m_usd", 0.60)),
        ),
    }

    labeled = [r for r in results if r.ground_truth is not None]
    if labeled:
        y_true = [float(r.ground_truth) for r in labeled]  # type: ignore[arg-type]
        y_pred = [float(r.final_score) for r in labeled]
        summary["metrics"] = compute_similarity_metrics(y_true, y_pred)

    summary_path = Path(args.summary) if args.summary else out_path.with_suffix(".summary.json")
    save_json(summary, summary_path)

    print(json.dumps(summary, indent=2))
    print(f"Saved per-pair MARG traces to: {out_path}")
    print(f"Saved summary report to: {summary_path}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    sample_path = Path(args.input)
    pairs = load_patent_pairs(sample_path)
    llm_config = LLMConfig(
        provider=args.provider,
        model=args.model,
        temperature=0.2,
        seed=42,
        base_url=args.base_url,
    )
    client = create_llm_client(llm_config)
    engine = PatentMindMARG(client, MARGConfig(parallel_steps=True))
    results = engine.evaluate_dataset(pairs, show_progress=False)

    for res in results:
        dw = res.dynamic_weighting
        print("=" * 72)
        print(f"Pair: {res.pair_id} ({res.patent_a_id} vs {res.patent_b_id})")
        print(
            f"Dimension Scores: S_T={res.similarity_technical.score:.3f}, "
            f"S_D={res.similarity_domain.score:.3f}, "
            f"S_C={res.similarity_claim.score:.3f}"
        )
        if dw is not None:
            print(
                f"Dynamic Weighting DAG: R_domain={dw.domain_relationship.category} | "
                f"D_info={dw.info_distribution.pattern} | "
                f"V_cross={dw.cross_validation.score:.3f}"
            )
            print(
                f"Derived Weights: w_T={dw.dynamic_weights.w_technical:.3f}, "
                f"w_D={dw.dynamic_weights.w_domain:.3f}, "
                f"w_C={dw.dynamic_weights.w_claim:.3f}"
            )
            print(f"Justification: {dw.dynamic_weights.justification}")
        gt_str = f"{res.ground_truth:.3f}" if res.ground_truth is not None else "N/A"
        print(f"Final Similarity Score: {res.final_score:.3f} (Ground Truth: {gt_str})")
    print("=" * 72)
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    cfg = load_yaml_config(args.config) if args.config else {}
    pairs = load_patent_pairs(args.input)
    if args.limit is not None:
        pairs = pairs[: args.limit]

    if args.strategy in VALID_PROMPTING_STRATEGIES:
        llm_config = _build_llm_config(args, cfg)
        client = create_llm_client(llm_config)
        runner = PromptingBaselineRunner(
            client,
            sc_samples=args.sc_samples,
            sc_temperature=args.sc_temperature,
        )
        preds = runner.evaluate_dataset(pairs, strategy=args.strategy, show_progress=not args.quiet)
        records = [p.to_dict() for p in preds]
    elif args.strategy == "word2vec":
        preds = evaluate_word2vec_baseline(pairs, pretrained_path=args.pretrained_w2v)
        records = [p.to_dict() for p in preds]
    else:
        preds = evaluate_transformer_embedding_baseline(
            pairs,
            preset_or_model=args.embedding_model or args.strategy,
            batch_size=args.batch_size,
            show_progress=not args.quiet,
        )
        records = [p.to_dict() for p in preds]

    out_path = Path(args.output)
    save_jsonl(records, out_path)

    labeled = [r for r in records if r.get("ground_truth") is not None]
    summary: dict[str, Any] = {"strategy": args.strategy, "n_evaluated": len(records)}
    if labeled:
        y_true = [float(r["ground_truth"]) for r in labeled]
        y_pred = [float(r["final_score"]) for r in labeled]
        summary["metrics"] = compute_similarity_metrics(y_true, y_pred)

    summary_path = out_path.with_suffix(".summary.json")
    save_json(summary, summary_path)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ablate(args: argparse.Namespace) -> int:
    records = load_jsonl(args.predictions)
    ablation_summary = summarize_ablations(records)
    if args.output:
        save_json(ablation_summary, args.output)
    print(json.dumps(ablation_summary, indent=2))
    return 0


def _cmd_regress(args: argparse.Namespace) -> int:
    records = load_jsonl(args.predictions)
    reg_summary = evaluate_regression_baselines(records, n_splits=args.folds, seed=args.seed)
    if args.output:
        save_json(reg_summary, args.output)
    print(json.dumps(reg_summary, indent=2))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    records = load_jsonl(args.predictions)
    labeled = [r for r in records if r.get("ground_truth") is not None]
    report: dict[str, Any] = {
        "efficiency": compute_efficiency_summary(records),
    }
    if labeled:
        y_true = [float(r["ground_truth"]) for r in labeled]
        y_pred = [float(r["final_score"]) for r in labeled]
        report["overall_metrics"] = compute_similarity_metrics(y_true, y_pred)
        report["ipc_errors"] = analyze_errors_by_ipc(labeled, level=args.ipc_level)
        report["top_errors"] = extract_top_errors(labeled, top_k=args.top_k)

    if args.output:
        save_json(report, args.output)
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="patentmind",
        description="PatentMind: Multi-Aspect Reasoning Graph (MARG) for Patent Similarity Evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser("demo", help="Run a quick demo on synthetic sample patent pairs.")
    p_demo.add_argument("--input", type=str, default="data/sample_pairs.jsonl")
    p_demo.add_argument("--provider", type=str, default="mock")
    p_demo.add_argument("--model", type=str, default="mock-gpt-4o-mini")
    p_demo.add_argument("--base-url", type=str, default=None)
    p_demo.set_defaults(func=_cmd_demo)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run PatentMind MARG on a JSONL/CSV dataset.")
    p_eval.add_argument("--input", type=str, required=True, help="Input .jsonl or .csv dataset.")
    p_eval.add_argument("--output", type=str, required=True, help="Output .jsonl file for MARG traces.")
    p_eval.add_argument("--summary", type=str, default=None, help="Optional summary .json path.")
    p_eval.add_argument("--ablation", type=str, choices=VALID_ABLATIONS, default=None)
    p_eval.add_argument("--limit", type=int, default=None, help="Evaluate only the first N pairs.")
    p_eval.add_argument("--sequential", action="store_true", help="Disable parallel MARG node execution.")
    p_eval.add_argument("--no-cache", action="store_true", help="Disable per-patent feature extraction cache.")
    p_eval.add_argument(
        "--llm-final-score",
        action="store_true",
        help="Also invoke the Appendix E LLM prompt alongside deterministic Eq. (3).",
    )
    p_eval.add_argument("--quiet", action="store_true")
    _add_common_llm_args(p_eval)
    p_eval.set_defaults(func=_cmd_evaluate)

    # baseline
    baseline_choices = list(VALID_PROMPTING_STRATEGIES) + ["word2vec"] + list(EMBEDDING_PRESETS.keys())
    p_base = sub.add_parser("baseline", help="Run Section 5.1/5.2 prompting or embedding baselines.")
    p_base.add_argument("--strategy", type=str, choices=baseline_choices, required=True)
    p_base.add_argument("--input", type=str, required=True)
    p_base.add_argument("--output", type=str, required=True)
    p_base.add_argument("--limit", type=int, default=None)
    p_base.add_argument("--sc-samples", type=int, default=5, help="CoT samples for self_consistency.")
    p_base.add_argument("--sc-temperature", type=float, default=0.7)
    p_base.add_argument("--embedding-model", type=str, default=None, help="Override HF model name.")
    p_base.add_argument("--pretrained-w2v", type=str, default=None, help="Optional pretrained Word2Vec path.")
    p_base.add_argument("--batch-size", type=int, default=8)
    p_base.add_argument("--quiet", action="store_true")
    _add_common_llm_args(p_base)
    p_base.set_defaults(func=_cmd_baseline)

    # ablate
    p_abl = sub.add_parser("ablate", help="Run Section 6.1 (Table 7) ablations from saved MARG JSONL.")
    p_abl.add_argument("--predictions", type=str, required=True)
    p_abl.add_argument("--output", type=str, default=None)
    p_abl.set_defaults(func=_cmd_ablate)

    # regress
    p_reg = sub.add_parser("regress", help="Run Section 5.4 (Table 5) regression baselines from saved MARG JSONL.")
    p_reg.add_argument("--predictions", type=str, required=True)
    p_reg.add_argument("--folds", type=int, default=5)
    p_reg.add_argument("--seed", type=int, default=42)
    p_reg.add_argument("--output", type=str, default=None)
    p_reg.set_defaults(func=_cmd_regress)

    # analyze
    p_ana = sub.add_parser("analyze", help="Run Section 7 residual, IPC-level, and top-K error analysis.")
    p_ana.add_argument("--predictions", type=str, required=True)
    p_ana.add_argument("--ipc-level", type=str, choices=("section", "subclass", "full"), default="subclass")
    p_ana.add_argument("--top-k", type=int, default=50)
    p_ana.add_argument("--output", type=str, default=None)
    p_ana.set_defaults(func=_cmd_analyze)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
