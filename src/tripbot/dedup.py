"""Khử trùng lặp: exact (hash) + near-duplicate (MinHash + LSH, Jaccard ~0.8 trên shingle 5 từ).

Blog du lịch copy/xào lại nhau rất nhiều => nếu không dedup, retriever sẽ trả về top-k toàn cùng một nội dung.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

from datasketch import MinHash, MinHashLSH
from loguru import logger

from tripbot.config import settings
from tripbot.schemas import Document

SHINGLE = 5
NUM_PERM = 128
THRESHOLD = 0.8
_TOKEN = re.compile(r"\w+", re.U)
# nguồn càng đứng trước càng được ưu tiên làm bản gốc khi độ dài ngang nhau
AUTHORITY = ["dalat_travel", "pystravel", "vietnambooking", "vietnamdiscovery", "dalattrip", "mytour"]


def shingles(text: str, k: int = SHINGLE) -> set[str]:
    toks = _TOKEN.findall(text.lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def minhash(sh: set[str]) -> MinHash:
    m = MinHash(num_perm=NUM_PERM)
    for s in sh:
        m.update(s.encode("utf8"))
    return m


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _rank(d: Document) -> tuple:
    auth = AUTHORITY.index(d.source) if d.source in AUTHORITY else len(AUTHORITY)
    return (-d.text_len, auth, d.doc_id)  # dài nhất trước, rồi nguồn uy tín


def find_duplicates(docs: list[Document]) -> dict[str, str]:
    """Trả về {doc_id_trùng: doc_id_gốc}."""
    dup: dict[str, str] = {}
    # 1) exact
    by_hash: dict[str, list[Document]] = defaultdict(list)
    for d in docs:
        by_hash[d.content_hash].append(d)
    for group in by_hash.values():
        if len(group) > 1:
            group.sort(key=_rank)
            for d in group[1:]:
                dup[d.doc_id] = group[0].doc_id
    # 2) near-duplicate
    survivors = [d for d in docs if d.doc_id not in dup]
    sh = {d.doc_id: shingles(d.markdown) for d in survivors}
    lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
    mh = {}
    for d in survivors:
        if not sh[d.doc_id]:
            continue
        mh[d.doc_id] = minhash(sh[d.doc_id])
        lsh.insert(d.doc_id, mh[d.doc_id])
    by_id = {d.doc_id: d for d in survivors}
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for did, m in mh.items():
        for other in lsh.query(m):
            if other != did and jaccard(sh[did], sh[other]) >= THRESHOLD:  # xác minh Jaccard thật
                a, b = find(did), find(other)
                if a != b:
                    parent[b] = a
    groups: dict[str, list[Document]] = defaultdict(list)
    for did in mh:
        groups[find(did)].append(by_id[did])
    for g in groups.values():
        if len(g) > 1:
            g.sort(key=_rank)
            for d in g[1:]:
                dup[d.doc_id] = g[0].doc_id
    return dup


def dedup_all() -> None:
    src = settings.interim_dir / "documents_clean.jsonl"
    docs = [Document.model_validate_json(x) for x in src.read_text(encoding="utf8").splitlines() if x.strip()]
    dup = find_duplicates(docs)
    for d in docs:
        d.duplicate_of = dup.get(d.doc_id)
    kept = [d for d in docs if not d.duplicate_of]
    (settings.interim_dir / "documents_dedup.jsonl").write_text(
        "\n".join(d.model_dump_json() for d in kept) + "\n", encoding="utf8"
    )
    (settings.interim_dir / "dedup_map.json").write_text(json.dumps(dup, indent=1), encoding="utf8")
    stats = {"input": len(docs), "duplicates": len(dup), "kept": len(kept), "dup_rate": round(len(dup) / max(1, len(docs)), 4)}
    (settings.interim_dir / "dedup_stats.json").write_text(json.dumps(stats), encoding="utf8")
    logger.info("dedup: {}", stats)
