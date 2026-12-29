"""Chạy đánh giá & Ablation Study (Giai đoạn 5) -> reports/eval_results.json + reports/eval_report.md."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from loguru import logger

from tripbot.config import settings
from tripbot.eval_dataset import load_golden_dataset
from tripbot.eval_judge import compute_context_relevance, compute_faithfulness, judge_answer
from tripbot.eval_metrics import dedupe_doc_ids, hit_at_k, mrr_at_k, ndcg_at_k, percentile, recall_at_k
from tripbot.generate import build_context, extract_used_citations, generate_answer, rewrite_query
from tripbot.retrieval import Retriever
from tripbot.schemas import EvalItemResult


@dataclass(frozen=True)
class EvalConfig:
    name: str
    mode: str
    expand_window: bool = False
    rewrite: bool = False


ALL_CONFIGS: dict[str, EvalConfig] = {
    "naive": EvalConfig("naive", mode="naive"),
    "hybrid": EvalConfig("hybrid", mode="hybrid"),
    "rerank": EvalConfig("rerank", mode="rerank"),
    "rerank_window": EvalConfig("rerank_window", mode="rerank", expand_window=True),
    "rerank_rewrite": EvalConfig("rerank_rewrite", mode="rerank", rewrite=True),
}
DEFAULT_GEN_CONFIGS = ["naive", "rerank", "rerank_window"]


def _load_ans_cache(path) -> dict[str, dict]:
    data: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                data[r["key"]] = r
    return data


def _append_ans_cache(path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def run_eval(
    config_names: list[str] | None = None,
    gen_config_names: list[str] | None = None,
    k: int = 5,
    limit: int | None = None,
    skip_gen: bool = False,
) -> dict:
    samples = load_golden_dataset()
    if limit:
        in_d = [s for s in samples if not s.is_unanswerable][:limit]
        oos = [s for s in samples if s.is_unanswerable][: max(1, min(2, limit))]
        samples = in_d + oos

    chosen = [ALL_CONFIGS[n] for n in (config_names or list(ALL_CONFIGS))]
    gen_set = set() if skip_gen else set(gen_config_names if gen_config_names is not None else DEFAULT_GEN_CONFIGS)
    ans_cache_path = settings.cache_dir / "eval_answers_v1.jsonl"
    ans_cache = _load_ans_cache(ans_cache_path)

    all_items: list[EvalItemResult] = []
    retrieval_summary: dict[str, dict[str, float]] = {}
    gen_summary: dict[str, dict[str, float]] = {}

    with Retriever() as ret:
        for cfg in chosen:
            logger.info("=== Config `{}` (gen={}) ===", cfg.name, cfg.name in gen_set)
            cfg_items: list[EvalItemResult] = []
            for idx, sample in enumerate(samples, start=1):
                search_q = sample.question
                rw_ms = 0.0
                if cfg.rewrite:
                    t_rw = time.perf_counter()
                    search_q, _ = rewrite_query(sample.question)
                    rw_ms = round((time.perf_counter() - t_rw) * 1000, 1)

                chunks, timings = ret.search(search_q, mode=cfg.mode, k=k)
                if cfg.rewrite:
                    timings["rewrite_ms"] = rw_ms
                ret_cids = [c.chunk_id for c in chunks]
                ret_dids = dedupe_doc_ids([c.doc_id for c in chunks])

                item = EvalItemResult(
                    qid=sample.qid,
                    config=cfg.name,
                    question=sample.question,
                    is_unanswerable=sample.is_unanswerable,
                    rewritten_query=search_q if cfg.rewrite else None,
                    retrieved_chunk_ids=ret_cids,
                    retrieved_doc_ids=ret_dids,
                    timings_ms=dict(timings),
                )
                if not sample.is_unanswerable:
                    item.chunk_hit = hit_at_k(ret_cids, sample.gold_chunk_ids, k)
                    item.chunk_recall = recall_at_k(ret_cids, sample.gold_chunk_ids, k)
                    item.chunk_mrr = mrr_at_k(ret_cids, sample.gold_chunk_ids, k)
                    item.chunk_ndcg = ndcg_at_k(ret_cids, sample.gold_chunk_ids, k)
                    item.doc_hit = hit_at_k(ret_dids, sample.gold_doc_ids, k)
                    item.doc_mrr = mrr_at_k(ret_dids, sample.gold_doc_ids, k)

                if cfg.name in gen_set and chunks:
                    ctx_chunks = ret.expander.expand(chunks) if cfg.expand_window else chunks
                    context, all_cites, _ = build_context(ctx_chunks)
                    akey = hashlib.sha256(f"{sample.qid}|{cfg.name}|v1".encode()).hexdigest()[:32]
                    if akey in ans_cache:
                        ans_text = ans_cache[akey]["answer"]
                        gen_ms = ans_cache[akey].get("generate_ms", 0.0)
                    else:
                        t_g = time.perf_counter()
                        ans_text, model_used, usage = generate_answer(sample.question, context)
                        gen_ms = round((time.perf_counter() - t_g) * 1000, 1)
                        rec = {
                            "key": akey,
                            "qid": sample.qid,
                            "config": cfg.name,
                            "model": model_used,
                            "answer": ans_text,
                            "generate_ms": gen_ms,
                            "usage": usage,
                        }
                        ans_cache[akey] = rec
                        _append_ans_cache(ans_cache_path, rec)
                    item.timings_ms["generate_ms"] = gen_ms
                    item.answer = ans_text
                    item.citation_count = len(extract_used_citations(ans_text, all_cites))

                    verdict, _ = judge_answer(sample, context, ans_text, cfg.name)
                    item.faithfulness = compute_faithfulness(verdict, sample.is_unanswerable)
                    item.answer_relevancy = round(verdict.answer_relevancy, 4)
                    item.answer_correctness = round(verdict.answer_correctness, 4)
                    item.context_relevance = compute_context_relevance(verdict)
                    item.refused_correctly = verdict.refused_correctly
                    item.judge_reason = verdict.reason

                item.timings_ms["total_ms"] = round(sum(v for v in item.timings_ms.values()), 1)
                cfg_items.append(item)
                if idx % 10 == 0 or idx == len(samples):
                    logger.info("[{}] {}/{}", cfg.name, idx, len(samples))

            all_items.extend(cfg_items)
            in_items = [x for x in cfg_items if not x.is_unanswerable]
            ret_lat = [
                x.timings_ms.get("rewrite_ms", 0.0)
                + x.timings_ms.get("embed_ms", 0.0)
                + x.timings_ms.get("search_ms", 0.0)
                + x.timings_ms.get("rerank_ms", 0.0)
                for x in in_items
            ]
            retrieval_summary[cfg.name] = {
                "chunk_hit": _mean([x.chunk_hit for x in in_items]),
                "chunk_recall": _mean([x.chunk_recall for x in in_items]),
                "chunk_mrr": _mean([x.chunk_mrr for x in in_items]),
                "chunk_ndcg": _mean([x.chunk_ndcg for x in in_items]),
                "doc_hit": _mean([x.doc_hit for x in in_items]),
                "doc_mrr": _mean([x.doc_mrr for x in in_items]),
                "lat_p50_ms": round(percentile(ret_lat, 50), 1),
                "lat_p95_ms": round(percentile(ret_lat, 95), 1),
            }
            if cfg.name in gen_set:
                in_judged = [x for x in in_items if x.faithfulness is not None]
                oos_judged = [x for x in cfg_items if x.is_unanswerable and x.refused_correctly is not None]
                tot_lat = [x.timings_ms.get("total_ms", 0.0) for x in cfg_items if x.answer is not None]
                gen_summary[cfg.name] = {
                    "faithfulness": _mean([x.faithfulness for x in in_judged if x.faithfulness is not None]),
                    "answer_relevancy": _mean([x.answer_relevancy for x in in_judged if x.answer_relevancy is not None]),
                    "answer_correctness": _mean([x.answer_correctness for x in in_judged if x.answer_correctness is not None]),
                    "context_relevance": _mean([x.context_relevance for x in in_judged if x.context_relevance is not None]),
                    "citation_rate": _mean([1.0 if x.citation_count >= 1 else 0.0 for x in in_judged]),
                    "refusal_accuracy": _mean([1.0 if x.refused_correctly else 0.0 for x in oos_judged]),
                    "total_p50_ms": round(percentile(tot_lat, 50), 1),
                }

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "k": k,
        "n_in_domain": sum(1 for s in samples if not s.is_unanswerable),
        "n_out_of_scope": sum(1 for s in samples if s.is_unanswerable),
        "retrieval_summary": retrieval_summary,
        "generation_summary": gen_summary,
        "items": [it.model_dump(mode="json") for it in all_items],
    }
    json_path = settings.reports_dir / "eval_results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf8")
    _write_report_md(payload, settings.reports_dir / "eval_report.md")
    logger.info("Đã ghi {} và {}", json_path, settings.reports_dir / "eval_report.md")
    return payload


def _write_report_md(payload: dict, path) -> None:
    k = payload["k"]
    rs = payload["retrieval_summary"]
    gs = payload["generation_summary"]
    items = payload["items"]

    lines = [
        "# Báo cáo đánh giá & Ablation RAG — TripBot GĐ5",
        "",
        f"_Sinh tự động lúc {payload['generated_at'][:16]} UTC bằng `tripbot eval run` "
        f"(k={k}, {payload['n_in_domain']} câu in-domain, {payload['n_out_of_scope']} câu out-of-scope)._",
        "",
        "## 1. Bảng Retrieval Ablation (in-domain)",
        "",
        f"| Config | Chunk Hit@{k} | Recall@{k} | MRR@{k} | NDCG@{k} | Doc Hit@{k} | Doc MRR@{k} | Lat p50 (ms) | Lat p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rs.items():
        lines.append(
            f"| `{name}` | {m['chunk_hit']:.3f} | {m['chunk_recall']:.3f} | {m['chunk_mrr']:.3f} | "
            f"{m['chunk_ndcg']:.3f} | {m['doc_hit']:.3f} | {m['doc_mrr']:.3f} | "
            f"{m['lat_p50_ms']:.1f} | {m['lat_p95_ms']:.1f} |"
        )
    lines.append("")

    if gs:
        lines += [
            "## 2. Bảng End-to-End Generation Ablation (RAGAS-style Judge)",
            "",
            "| Config | Faithfulness | Answer Relevancy | Answer Correctness | Context Relevance | Citation Rate | Refusal Acc | Total p50 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, m in gs.items():
            lines.append(
                f"| `{name}` | {m['faithfulness']:.3f} | {m['answer_relevancy']:.3f} | "
                f"{m['answer_correctness']:.3f} | {m['context_relevance']:.3f} | "
                f"{m['citation_rate']:.3f} | {m['refusal_accuracy']:.3f} | {m['total_p50_ms']:.1f} |"
            )
        lines.append("")

    # Error analysis: top 5 miss retrieval ở rerank
    target_ret = "rerank" if "rerank" in rs else next(iter(rs))
    misses = [
        it for it in items
        if it["config"] == target_ret and not it["is_unanswerable"] and it["chunk_hit"] == 0.0
    ][:5]
    lines += [f"## 3. Error Analysis — Retrieval Miss ở `{target_ret}` (tối đa 5 câu)", ""]
    if misses:
        for it in misses:
            lines.append(
                f"- `{it['qid']}` **{it['question']}** (doc_hit={it['doc_hit']:.0f}, "
                f"retrieved_chunks={it['retrieved_chunk_ids'][:3]})"
            )
    else:
        lines.append("_(Không có câu miss ở chunk-level.)_")
    lines.append("")

    # Error analysis: top 5 câu điểm Faithfulness/Correctness thấp nhất
    target_gen = "rerank" if "rerank" in gs else (next(iter(gs)) if gs else None)
    if target_gen:
        bad_gen = sorted(
            [
                it for it in items
                if it["config"] == target_gen and not it["is_unanswerable"] and it["faithfulness"] is not None
            ],
            key=lambda x: ((x["faithfulness"] or 0.0) + (x["answer_correctness"] or 0.0)),
        )[:5]
        lines += [f"## 4. Error Analysis — Generation điểm thấp nhất ở `{target_gen}` (tối đa 5 câu)", ""]
        for it in bad_gen:
            lines.append(
                f"- `{it['qid']}` **{it['question']}** — faith={it['faithfulness']:.2f}, "
                f"corr={it['answer_correctness']:.2f}, rel={it['answer_relevancy']:.2f} | "
                f"Lý do: _{it['judge_reason']}_"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf8")
