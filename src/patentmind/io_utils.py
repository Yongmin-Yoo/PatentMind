"""Dataset loading, lossless JSONL persistence, and YAML configuration helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import yaml

from patentmind.schemas import MARGResult, PatentDocument, PatentPair


def likert_to_unit(score: float, likert_min: float = 1.0, likert_max: float = 5.0) -> float:
    """Convert a Likert-scale score (default 1 to 5) into [0.0, 1.0]."""
    if likert_max <= likert_min:
        raise ValueError("likert_max must be strictly greater than likert_min.")
    norm = (float(score) - likert_min) / (likert_max - likert_min)
    return max(0.0, min(1.0, norm))


def _parse_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _pair_from_jsonl_obj(
    obj: dict[str, Any],
    idx: int,
    likert_min: float = 1.0,
    likert_max: float = 5.0,
) -> PatentPair:
    pair_id = str(obj.get("pair_id") or f"pair_{idx:04d}")
    pa_raw = obj.get("patent_a")
    pb_raw = obj.get("patent_b")
    if not isinstance(pa_raw, dict) or not isinstance(pb_raw, dict):
        raise ValueError(
            f"Record '{pair_id}' must contain 'patent_a' and 'patent_b' dictionary objects."
        )
    patent_a = PatentDocument.from_dict(pa_raw, default_id=f"{pair_id}_A")
    patent_b = PatentDocument.from_dict(pb_raw, default_id=f"{pair_id}_B")

    likert = _parse_optional_float(obj.get("likert_score"))
    gt = _parse_optional_float(obj.get("ground_truth"))
    if gt is None and likert is not None:
        gt = likert_to_unit(likert, likert_min=likert_min, likert_max=likert_max)

    ann = obj.get("annotator_scores")
    annotator_scores = [float(x) for x in ann] if isinstance(ann, list) and ann else None
    rationale = obj.get("rationale")
    reserved = {
        "pair_id",
        "patent_a",
        "patent_b",
        "ground_truth",
        "likert_score",
        "annotator_scores",
        "rationale",
    }
    metadata = {k: v for k, v in obj.items() if k not in reserved}

    return PatentPair(
        pair_id=pair_id,
        patent_a=patent_a,
        patent_b=patent_b,
        ground_truth=gt,
        likert_score=likert,
        annotator_scores=annotator_scores,
        rationale=str(rationale) if rationale is not None else None,
        metadata=metadata,
    )


def _pair_from_csv_row(
    row: dict[str, str],
    idx: int,
    likert_min: float = 1.0,
    likert_max: float = 5.0,
) -> PatentPair:
    pair_id = (row.get("pair_id") or "").strip() or f"pair_{idx:04d}"
    patent_a = PatentDocument.from_dict(
        {
            "patent_id": row.get("patent_a_id") or f"{pair_id}_A",
            "title": row.get("patent_a_title", ""),
            "abstract": row.get("patent_a_abstract", ""),
            "claims": row.get("patent_a_claims", ""),
            "ipc_codes": row.get("patent_a_ipc_codes", ""),
        },
        default_id=f"{pair_id}_A",
    )
    patent_b = PatentDocument.from_dict(
        {
            "patent_id": row.get("patent_b_id") or f"{pair_id}_B",
            "title": row.get("patent_b_title", ""),
            "abstract": row.get("patent_b_abstract", ""),
            "claims": row.get("patent_b_claims", ""),
            "ipc_codes": row.get("patent_b_ipc_codes", ""),
        },
        default_id=f"{pair_id}_B",
    )
    likert = _parse_optional_float(row.get("likert_score"))
    gt = _parse_optional_float(row.get("ground_truth"))
    if gt is None and likert is not None:
        gt = likert_to_unit(likert, likert_min=likert_min, likert_max=likert_max)
    rationale = (row.get("rationale") or "").strip() or None
    return PatentPair(
        pair_id=pair_id,
        patent_a=patent_a,
        patent_b=patent_b,
        ground_truth=gt,
        likert_score=likert,
        rationale=rationale,
    )


def load_patent_pairs(
    path: str | Path,
    likert_min: float = 1.0,
    likert_max: float = 5.0,
) -> list[PatentPair]:
    """Load patent pairs from a .jsonl or .csv file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    pairs: list[PatentPair] = []
    if suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                pairs.append(_pair_from_jsonl_obj(obj, idx, likert_min=likert_min, likert_max=likert_max))
    elif suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                pairs.append(_pair_from_csv_row(row, idx, likert_min=likert_min, likert_max=likert_max))
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Expected '.jsonl' or '.csv'.")
    return pairs


def save_jsonl(records: Iterable[MARGResult | dict[str, Any]], path: str | Path) -> Path:
    """Write records losslessly to JSONL (without rounding intermediate floats)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            payload = rec.to_dict() if isinstance(rec, MARGResult) else rec
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return out_path


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {in_path}")
    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def save_json(payload: Any, path: str | Path) -> Path:
    """Write a formatted JSON summary file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
