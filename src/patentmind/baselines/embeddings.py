"""Embedding-based and patent-specific baseline methods (Section 5.1, Table 2).

Optional dependencies (`torch`, `transformers`, `gensim`) are imported lazily so
that the core LLM-based PatentMind framework runs without heavy ML packages.
No pretrained weights are bundled; HuggingFace models are loaded by identifier
or local path when invoked.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import numpy as np
from tqdm import tqdm

from patentmind.schemas import PatentDocument, PatentPair

EMBEDDING_PRESETS: dict[str, str] = {
    "bert": "bert-base-uncased",
    "bert_for_patent": "anferico/bert-for-patents",
    "scibert": "allenai/scibert_scivocab_uncased",
    # For Patent-GPT-J, pass a local checkpoint or HuggingFace identifier via --model-name
    "patent_gpt_j": "EleutherAI/gpt-j-6B",
}


@dataclass
class EmbeddingPrediction:
    """Cosine similarity output for a single patent pair."""

    pair_id: str
    method: str
    model_name: str
    final_score: float
    raw_cosine: float
    ground_truth: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    na = float(np.linalg.norm(vec_a))
    nb = float(np.linalg.norm(vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (na * nb))


def _patent_text(patent: PatentDocument) -> str:
    return f"{patent.title}. {patent.abstract} {patent.claims}".strip()


def evaluate_word2vec_baseline(
    pairs: Sequence[PatentPair],
    vector_size: int = 128,
    window: int = 5,
    min_count: int = 1,
    epochs: int = 20,
    seed: int = 42,
    pretrained_path: Optional[str] = None,
) -> list[EmbeddingPrediction]:
    """Evaluate a Word2Vec mean-pooling cosine similarity baseline."""
    try:
        from gensim.models import KeyedVectors, Word2Vec
    except ImportError as exc:
        raise ImportError(
            "The 'gensim' package is required for the Word2Vec baseline. "
            "Install with `pip install patentmind[baselines]`."
        ) from exc

    def _tok(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    corpus_tokens: list[list[str]] = []
    for p in pairs:
        corpus_tokens.append(_tok(_patent_text(p.patent_a)))
        corpus_tokens.append(_tok(_patent_text(p.patent_b)))

    if pretrained_path:
        kv = KeyedVectors.load_word2vec_format(pretrained_path, binary=pretrained_path.endswith(".bin"))
        model_label = pretrained_path
    else:
        w2v = Word2Vec(
            sentences=corpus_tokens,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=1,
            epochs=epochs,
            seed=seed,
        )
        kv = w2v.wv
        model_label = f"word2vec(dim={vector_size})"

    def _embed(tokens: list[str]) -> np.ndarray:
        vecs = [kv[w] for w in tokens if w in kv]
        if not vecs:
            return np.zeros(kv.vector_size, dtype=float)
        return np.mean(vecs, axis=0)

    preds: list[EmbeddingPrediction] = []
    for pair in pairs:
        va = _embed(_tok(_patent_text(pair.patent_a)))
        vb = _embed(_tok(_patent_text(pair.patent_b)))
        cos = _cosine_similarity(va, vb)
        score = max(0.0, min(1.0, 0.5 * (cos + 1.0)))
        preds.append(
            EmbeddingPrediction(
                pair_id=pair.pair_id,
                method="word2vec",
                model_name=model_label,
                final_score=score,
                raw_cosine=cos,
                ground_truth=pair.ground_truth,
            )
        )
    return preds


def evaluate_transformer_embedding_baseline(
    pairs: Sequence[PatentPair],
    preset_or_model: str = "scibert",
    max_length: int = 512,
    batch_size: int = 8,
    device: Optional[str] = None,
    show_progress: bool = True,
) -> list[EmbeddingPrediction]:
    """Evaluate BERT / BERT-for-Patent / SciBERT / Patent-GPT-J mean-pooled cosine similarity."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "PyTorch and HuggingFace Transformers are required for neural embedding baselines. "
            "Install with `pip install patentmind[baselines]`."
        ) from exc

    model_name = EMBEDDING_PRESETS.get(preset_or_model, preset_or_model)
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(model_name).to(target_device)
    model.eval()

    unique_texts: dict[str, str] = {}
    for pair in pairs:
        unique_texts[pair.patent_a.patent_id] = _patent_text(pair.patent_a)
        unique_texts[pair.patent_b.patent_id] = _patent_text(pair.patent_b)

    ids = list(unique_texts.keys())
    texts = [unique_texts[pid] for pid in ids]
    embeddings: dict[str, np.ndarray] = {}

    batches = range(0, len(texts), batch_size)
    iterator = tqdm(batches, desc=f"Encoding ({preset_or_model})") if show_progress else batches
    with torch.no_grad():
        for start in iterator:
            batch_ids = ids[start : start + batch_size]
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(target_device)
            outputs = model(**enc)
            hidden = outputs.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled_np = pooled.detach().cpu().numpy()
            for pid, vec in zip(batch_ids, pooled_np):
                embeddings[pid] = vec

    preds: list[EmbeddingPrediction] = []
    for pair in pairs:
        cos = _cosine_similarity(
            embeddings[pair.patent_a.patent_id],
            embeddings[pair.patent_b.patent_id],
        )
        score = max(0.0, min(1.0, cos))
        preds.append(
            EmbeddingPrediction(
                pair_id=pair.pair_id,
                method=preset_or_model,
                model_name=model_name,
                final_score=score,
                raw_cosine=cos,
                ground_truth=pair.ground_truth,
            )
        )
    return preds
