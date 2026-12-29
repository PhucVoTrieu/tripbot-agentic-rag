"""CLI: `tripbot data <bước>`. Mỗi bước idempotent và có thể chạy lại."""

from __future__ import annotations

import asyncio
import sys

import typer
from loguru import logger

from tripbot.config import settings

app = typer.Typer(help="TripBot - pipeline dữ liệu & Agentic RAG du lịch Đà Lạt", no_args_is_help=True)
data = typer.Typer(help="Giai đoạn 2: thu thập & chuẩn bị dữ liệu", no_args_is_help=True)
index = typer.Typer(help="Giai đoạn 3: chunking, embedding & Qdrant Vector DB", no_args_is_help=True)
rag = typer.Typer(help="Giai đoạn 4: RAG naive/hybrid/rerank + Gemini", no_args_is_help=True)
eval_app = typer.Typer(help="Giai đoạn 5: Golden Dataset, Metrics, Judge & Ablation", no_args_is_help=True)
agent_app = typer.Typer(help="Giai đoạn 6: Agentic RAG (LangGraph + SQL + Corrective RAG)", no_args_is_help=True)
app.add_typer(data, name="data")
app.add_typer(index, name="index")
app.add_typer(rag, name="rag")
app.add_typer(eval_app, name="eval")
app.add_typer(agent_app, name="agent")


@app.callback()
def _main() -> None:
    logger.remove()
    logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | {message}")
    settings.ensure_dirs()


@data.command()
def crawl(
    source: list[str] = typer.Option(None, "--source", "-s", help="Tên nguồn (mặc định: tất cả)"),
    limit: int = typer.Option(0, help="Giới hạn số URL mỗi nguồn (0 = không giới hạn)"),
    discover_only: bool = typer.Option(False, help="Chỉ liệt kê URL từ sitemap, không tải trang"),
) -> None:
    """Cào HTML thô từ các nguồn du lịch (tôn trọng robots.txt, rate-limit)."""
    from tripbot.crawl import Fetcher, crawl_source, discover_urls
    from tripbot.sources import SOURCES

    names = source or list(SOURCES)

    async def run() -> None:
        f = Fetcher()
        try:
            if discover_only:
                for n in names:
                    urls = await discover_urls(f, SOURCES[n])
                    logger.info("[{}] {} URL; ví dụ: {}", n, len(urls), urls[:2])
                return
            res = await asyncio.gather(*(crawl_source(f, SOURCES[n], limit or None) for n in names))
            for n, st in zip(names, res, strict=True):
                logger.info("[{}] kết quả: {}", n, st)
        finally:
            await f.aclose()

    asyncio.run(run())


@data.command()
def osm() -> None:
    """Tải POI từ OpenStreetMap (Overpass API)."""
    from tripbot.osm import fetch_osm

    fetch_osm()


@data.command()
def parse() -> None:
    """HTML thô -> Markdown + metadata (documents) và POI có cấu trúc."""
    from tripbot.parse import parse_all

    parse_all()


@data.command()
def clean() -> None:
    """Chuẩn hoá NFC, loại boilerplate, lọc ngôn ngữ & độ liên quan Đà Lạt."""
    from tripbot.clean import clean_all

    clean_all()


@data.command()
def dedup() -> None:
    """Khử trùng lặp exact + near-duplicate (MinHash LSH)."""
    from tripbot.dedup import dedup_all

    dedup_all()


@data.command()
def enrich(
    limit: int = typer.Option(0, help="Chỉ làm giàu N tài liệu (0 = tất cả)"),
    dry_run: bool = typer.Option(False, help="Chỉ đếm, không gọi API"),
    merge_only: bool = typer.Option(False, help="Chỉ hợp nhất cache hiện có, không gọi API"),
) -> None:
    """Làm giàu bằng Gemini (structured output) + cache."""
    from tripbot.enrich import enrich_all

    enrich_all(limit=limit or None, dry_run=dry_run, merge_only=merge_only)


@data.command()
def resolve() -> None:
    """Entity resolution: khớp địa điểm trích xuất với POI, gộp nguồn."""
    from tripbot.resolve import resolve_all

    resolve_all()


@data.command()
def validate() -> None:
    """Kiểm tra data contract + ràng buộc nghiệp vụ."""
    from tripbot.validate import validate_all

    validate_all()


@data.command()
def report() -> None:
    """Sinh reports/data_quality.md, extraction_review.csv, data/DATA_CARD.md, data/samples."""
    from tripbot.report import report_all

    report_all()


@data.command("all")
def all_(
    skip_crawl: bool = typer.Option(False, help="Bỏ qua bước cào (dùng cache raw)"),
    enrich_limit: int = typer.Option(0, help="Giới hạn số doc làm giàu"),
) -> None:
    """Chạy toàn bộ pipeline."""
    from tripbot.clean import clean_all
    from tripbot.dedup import dedup_all
    from tripbot.enrich import enrich_all
    from tripbot.osm import fetch_osm
    from tripbot.parse import parse_all
    from tripbot.report import report_all
    from tripbot.resolve import resolve_all
    from tripbot.validate import validate_all

    if not skip_crawl:
        crawl(source=None, limit=0, discover_only=False)
    fetch_osm()
    parse_all()
    clean_all()
    dedup_all()
    enrich_all(limit=enrich_limit or None)
    resolve_all()
    validate_all()
    report_all()


@index.command()
def chunk() -> None:
    """Structure-aware Markdown chunking + contextual prefix -> chunks.parquet."""
    from tripbot.chunking import chunk_all

    chunk_all()


@index.command()
def build(
    recreate: bool = typer.Option(False, help="Xoá collection cũ và lập chỉ mục lại từ đầu"),
) -> None:
    """Embed (BGE-M3 GPU + BM25 sparse) và upsert vào Qdrant."""
    from tripbot.qdrant_store import build_index

    build_index(recreate=recreate)


@index.command()
def search(
    query: str = typer.Argument(..., help="Câu truy vấn thử"),
    limit: int = typer.Option(5, help="Số kết quả"),
    mode: str = typer.Option("hybrid", help="dense | sparse | hybrid"),
    topic: str | None = typer.Option(None, help="Lọc theo topic (vd: ca_phe, am_thuc)"),
) -> None:
    """Tìm kiếm thử trong Qdrant để kiểm chứng chỉ mục GĐ3."""
    from rich import print as rprint

    from tripbot.qdrant_store import quick_search

    hits = quick_search(query, limit=limit, mode=mode, topic=topic)
    rprint(hits)


@index.command("all")
def index_all(recreate: bool = typer.Option(False, help="Tạo lại collection")) -> None:
    """Chạy toàn bộ Giai đoạn 3: chunk -> build."""
    from tripbot.chunking import chunk_all
    from tripbot.qdrant_store import build_index

    chunk_all()
    build_index(recreate=recreate)


@rag.command("ask")
def rag_ask(
    query: str = typer.Argument(..., help="Câu hỏi du lịch Đà Lạt"),
    mode: str = typer.Option("rerank", help="rerank | hybrid | naive"),
    k: int = typer.Option(5, help="Số chunk lấy ra"),
    topic: str | None = typer.Option(None, help="Lọc theo topic (vd: ca_phe, am_thuc)"),
    source: str | None = typer.Option(None, help="Lọc theo nguồn (vd: pystravel, dalat_travel)"),
    stream: bool = typer.Option(False, "--stream/--no-stream", help="In dần token khi Gemini sinh"),
    show_context: bool = typer.Option(False, help="In thêm các chunk đã truy xuất"),
    expand_window: bool = typer.Option(False, "--expand-window", help="Small-to-Big: mở rộng chunk ±1 cùng heading"),
    rewrite: bool = typer.Option(False, "--rewrite", help="Viết lại câu hỏi bằng Gemini trước khi truy xuất"),
) -> None:
    """Hỏi đáp RAG end-to-end với Gemini."""
    from tripbot.rag import answer as rag_answer

    if stream:
        typer.echo("=== TRẢ LỜI ===")
        res = rag_answer(
            query,
            mode=mode,
            k=k,
            topic=topic,
            source=source,
            stream=True,
            on_token=lambda tok: typer.echo(tok, nl=False),
            expand_window=expand_window,
            rewrite=rewrite,
        )
        typer.echo("\n")
    else:
        res = rag_answer(
            query,
            mode=mode,
            k=k,
            topic=topic,
            source=source,
            expand_window=expand_window,
            rewrite=rewrite,
        )
        typer.echo("=== TRẢ LỜI ===")
        typer.echo(res.answer)
        typer.echo()

    typer.echo("=== NGUỒN TRÍCH DẪN ===")
    if res.citations:
        for c in res.citations:
            typer.echo(f"[{c.n}] {c.title} ({c.source}) — {c.url}")
    else:
        typer.echo("(không có)")

    if show_context:
        typer.echo("\n=== CHUNKS TRUY XUẤT ===")
        for ch in res.retrieved:
            sc = f"rerank={ch.score_rerank:.4f} ret={ch.score_retrieval:.4f}" if ch.score_rerank is not None else f"ret={ch.score_retrieval:.4f}"
            typer.echo(f"#{ch.rank} [{sc}] {ch.title} > {ch.heading_path} ({ch.source})")

    t_str = ", ".join(f"{name}={val:.1f}ms" for name, val in res.timings_ms.items())
    typer.echo(f"\nModel: {res.model} | Mode: {res.mode} | Tokens: {res.usage} | Timings: {t_str}")


@rag.command("compare")
def rag_compare(
    k: int = typer.Option(5, help="Top-k cho mỗi chế độ"),
    generate: bool = typer.Option(False, "--generate/--no-generate", help="Sinh câu trả lời Gemini cho chế độ rerank"),
) -> None:
    """So sánh naive vs hybrid vs rerank trên PROBE_QUERIES -> reports/rag_compare.md."""
    from datetime import UTC, datetime

    from tripbot.probes import PROBE_QUERIES
    from tripbot.rag import answer as rag_answer
    from tripbot.retrieval import Retriever

    modes = ("naive", "hybrid", "rerank")
    lat: dict[str, dict[str, list[float]]] = {m: {"embed_ms": [], "search_ms": [], "rerank_ms": []} for m in modes}
    lines: list[str] = [
        "# So sánh truy xuất RAG: Naive vs Hybrid vs Rerank (GĐ4)",
        "",
        f"_Sinh tự động lúc {datetime.now(UTC):%Y-%m-%d %H:%M} UTC bằng `tripbot rag compare` (k={k}, generate={generate})._",
        "",
        "> Lưu ý: điểm số **không** cùng thang giữa 3 chế độ (naive = cosine, hybrid = RRF rank score, rerank = logit cross-encoder). Chỉ so sánh **thứ hạng** và chất lượng kết quả.",
        "",
    ]

    with Retriever() as ret:
        for i, (label, q) in enumerate(PROBE_QUERIES, start=1):
            logger.info("[{}/{}] {}", i, len(PROBE_QUERIES), q)
            lines.append(f"## {i}. [{label}] {q}")
            lines.append("")
            for m in modes:
                chunks, timings = ret.search(q, mode=m, k=k)
                for key in ("embed_ms", "search_ms", "rerank_ms"):
                    lat[m][key].append(timings.get(key, 0.0))
                t_txt = f"embed={timings['embed_ms']:.1f}ms, search={timings['search_ms']:.1f}ms"
                if m == "rerank":
                    t_txt += f", rerank={timings['rerank_ms']:.1f}ms"
                lines.append(f"### Mode `{m}` ({t_txt})")
                lines.append("")
                for c in chunks:
                    sc = c.score_rerank if m == "rerank" and c.score_rerank is not None else c.score_retrieval
                    hp = c.heading_path.replace("|", "/")
                    title = c.title.replace("|", "/")
                    lines.append(f"{c.rank}. `({sc:.4f})` **{title}** > {hp} _({c.source})_")
                lines.append("")
            if generate:
                try:
                    res = rag_answer(q, mode="rerank", k=k, retriever=ret)
                    lines.append(f"### Trả lời Gemini (`{res.model}`, {res.timings_ms.get('generate_ms', 0):.0f}ms)")
                    lines.append("")
                    lines.append(res.answer)
                    lines.append("")
                    if res.citations:
                        cites = " | ".join(f"[{c.n}] {c.title}" for c in res.citations)
                        lines.append(f"_Nguồn dùng: {cites}_")
                        lines.append("")
                except Exception as e:  # noqa: BLE001
                    logger.warning("compare generate lỗi '{}': {}", q, str(e)[:180])
                    lines.append(f"### Trả lời Gemini\n\n_Lỗi sinh câu trả lời: {str(e)[:200]}_\n")

    lines.append("## Tổng hợp độ trễ trung bình")
    lines.append("")
    lines.append("| Mode | embed_ms | search_ms | rerank_ms | tổng truy xuất (ms) |")
    lines.append("|---|---:|---:|---:|---:|")
    for m in modes:
        em = sum(lat[m]["embed_ms"]) / max(1, len(lat[m]["embed_ms"]))
        sm = sum(lat[m]["search_ms"]) / max(1, len(lat[m]["search_ms"]))
        rm = sum(lat[m]["rerank_ms"]) / max(1, len(lat[m]["rerank_ms"]))
        lines.append(f"| `{m}` | {em:.1f} | {sm:.1f} | {rm:.1f} | {em + sm + rm:.1f} |")
    lines.append("")

    out_path = settings.reports_dir / "rag_compare.md"
    out_path.write_text("\n".join(lines), encoding="utf8")
    logger.info("Đã ghi {}", out_path)


@eval_app.command("build-dataset")
def eval_build_dataset(
    n: int = typer.Option(35, help="Số câu hỏi in-domain cần sinh"),
    recreate: bool = typer.Option(False, "--recreate", help="Sinh lại dù đã có golden dataset"),
) -> None:
    """Sinh Golden Evaluation Dataset -> data/eval/golden_dalat_v1.jsonl."""
    from tripbot.eval_dataset import build_golden_dataset

    build_golden_dataset(n_in_domain=n, recreate=recreate)


@eval_app.command("run")
def eval_run(
    configs: str = typer.Option(
        "", help="Danh sách config retrieval cách nhau dấu phẩy (mặc định: tất cả 5)"
    ),
    gen_configs: str = typer.Option(
        "", help="Danh sách config chạy generation + judge (mặc định: naive,rerank,rerank_window)"
    ),
    k: int = typer.Option(5, help="Top-k cho retrieval metrics"),
    limit: int = typer.Option(0, help="Giới hạn số câu in-domain (0 = toàn bộ)"),
    skip_gen: bool = typer.Option(False, "--skip-gen", help="Chỉ chạy retrieval metrics, bỏ qua LLM gen/judge"),
) -> None:
    """Chạy ablation GĐ5 -> reports/eval_results.json + reports/eval_report.md."""
    from tripbot.eval_run import run_eval

    c_list = [x.strip() for x in configs.split(",") if x.strip()] or None
    g_list = [x.strip() for x in gen_configs.split(",") if x.strip()] or None
    run_eval(config_names=c_list, gen_config_names=g_list, k=k, limit=limit or None, skip_gen=skip_gen)


@agent_app.command("ask")
def agent_ask(
    query: str = typer.Argument(..., help="Câu hỏi du lịch Đà Lạt"),
    show_trace: bool = typer.Option(False, "--show-trace", help="In chi tiết các bước LangGraph"),
) -> None:
    """Hỏi đáp qua Agentic RAG (Router + SQL DuckDB + Qdrant Rerank + Corrective RAG)."""
    from tripbot.agent import run_agent

    res = run_agent(query)
    typer.echo(f"=== ROUTE: {res['route']} ===")
    typer.echo(res["answer"])
    if res["citations"]:
        typer.echo("\n=== NGUỒN TRÍCH DẪN ===")
        for c in res["citations"]:
            typer.echo(f"[{c['n']}] {c['title']} ({c['source']}) — {c['url']}")
    if res["sql_results"]:
        typer.echo(f"\n=== ĐỊA ĐIỂM TỪ DUCKDB ({len(res['sql_results'])}) ===")
        for r in res["sql_results"][:5]:
            dist = f" | cách {r['distance_km']} km" if r.get("distance_km") is not None else ""
            typer.echo(f"- {r['name']} ({r['category']}){dist} | {r.get('address') or 'chưa rõ ĐC'}")
    if show_trace:
        typer.echo("\n=== AGENT TRACE ===")
        for st in res["trace_steps"]:
            typer.echo("  • " + st)
    typer.echo(f"\nTimings: {res['timings_ms']}")


@app.command("plan")
def plan_cmd(
    request: str = typer.Argument(..., help="Yêu cầu lập lịch trình (vd: '2 ngày cho cặp đôi, 3 triệu')"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Tự động duyệt không dừng chờ nhập tay"),
) -> None:
    """Giai đoạn 7: Multi-Agent lập lịch trình + Human-in-the-Loop (HITL)."""
    import uuid

    from tripbot.planner import resume_plan, start_plan

    tid = uuid.uuid4().hex[:10]
    res = start_plan(request, thread_id=tid)
    while res["status"] == "interrupted":
        pl = res["interrupt_payload"] or {}
        if pl.get("type") == "need_info":
            typer.echo(f"\n[CẦN THÔNG TIN] {pl.get('question')}")
            ans = "2 ngày" if auto_approve else typer.prompt("Trả lời")
            res = resume_plan(tid, {"action": "answer", "answer": ans})
        else:
            typer.echo("\n=== LỊCH TRÌNH NHÁP (HITL) ===")
            typer.echo(pl.get("draft_itinerary", ""))
            if auto_approve:
                res = resume_plan(tid, {"action": "approve"})
            else:
                fb = typer.prompt("\nNhập 'approve' để duyệt, hoặc gõ góp ý chỉnh sửa")
                if fb.strip().lower() in ("approve", "ok", "duyet", "duyệt"):
                    res = resume_plan(tid, {"action": "approve"})
                else:
                    res = resume_plan(tid, {"action": "revise", "feedback": fb})

    typer.echo("\n=== LỊCH TRÌNH CHÍNH THỨC (ĐÃ DUYỆT) ===")
    typer.echo(res["state"].get("final_itinerary", ""))


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", help="Host lắng nghe"),
    port: int = typer.Option(8000, help="Cổng lắng nghe"),
) -> None:
    """Giai đoạn 8: Chạy FastAPI + Web Demo tại http://127.0.0.1:8000."""
    import uvicorn

    uvicorn.run("tripbot.api:app", host=host, port=port, reload=False)


@app.command("deploy-hf")
def deploy_hf_cmd(
    repo_id: str = typer.Argument("tripbot-dalat", help="Tên Space (vd 'tripbot-dalat' hoặc 'username/tripbot-dalat')"),
    private: bool = typer.Option(False, "--private", help="Tạo Space riêng tư"),
    no_qdrant_local: bool = typer.Option(False, "--no-qdrant-local", help="Không gói data/qdrant_local (khi dùng Qdrant Cloud)"),
) -> None:
    """Deploy container nhẹ (không PyTorch) lên Hugging Face Spaces (Docker SDK)."""
    from tripbot.deploy_hf import deploy_to_hf_space

    url = deploy_to_hf_space(repo_id=repo_id, private=private, include_qdrant_local=not no_qdrant_local)
    typer.echo(f"Space URL: {url}")


if __name__ == "__main__":
    app()
