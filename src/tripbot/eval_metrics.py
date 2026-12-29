"""Chỉ số đánh giá truy xuất (Retrieval Metrics) thuần toán học, 100% deterministic."""

from __future__ import annotations

import math
from collections.abc import Sequence


def dedupe_doc_ids(doc_ids: Sequence[str]) -> list[str]:
    """Khử trùng lặp `doc_id` nhưng giữ nguyên thứ tự xuất hiện đầu tiên."""
    seen: set[str] = set()
    out: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def hit_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int = 5) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    return 1.0 if any(rid in gold for rid in retrieved_ids[:k]) else 0.0


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int = 5) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & gold)
    return hits / len(gold)


def mrr_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int = 5) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    for rank, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int = 5) -> float:
    """Binary NDCG@k: DCG@k = sum(rel_i / log2(i + 1)), IDCG@k ứng với min(|gold|, k) tài liệu đúng ở đầu."""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for rank, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in gold and rid not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(rid)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Linear interpolation percentile (p trong [0, 100])."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (p / 100.0) * (len(xs) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))
