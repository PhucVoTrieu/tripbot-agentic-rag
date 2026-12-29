"""Crawler nền tảng: fetch lịch sự (robots.txt, rate-limit, retry), cache thô bất biến, manifest resumable.

Nguyên tắc:
* Mỗi domain có bộ giới hạn tốc độ riêng (>= min_interval_s + jitter).
* HTML thô được lưu nén gzip, đặt tên theo sha256(url) => parse lại không cần cào lại.
* manifest.jsonl là nguồn sự thật: URL đã có status trong manifest sẽ KHÔNG bị cào lại (idempotent).
* Tôn trọng robots.txt. Gặp 403/429/CAPTCHA => ghi nhận và bỏ qua, KHÔNG né tránh.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import random
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from loguru import logger
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from tripbot.config import Settings, settings
from tripbot.schemas import RawPage


def url_hash(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:24]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class SourceSpec:
    """Mô tả một nguồn: ở đâu có danh sách URL, URL nào đáng cào."""

    name: str
    domain: str
    sitemaps: list[str]
    url_ok: Callable[[str], bool]
    kind: str = "article"  # article | place_page | tour
    lang: str = "vi"
    sitemap_ok: Callable[[str], bool] = lambda _u: True
    min_interval_s: float | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)


class RetryableHTTP(Exception):
    pass


class DomainLimiter:
    def __init__(self, interval: float, jitter: float):
        self.interval, self.jitter = interval, jitter
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval + random.uniform(0, self.jitter)
        if delay:
            await asyncio.sleep(delay)


class Fetcher:
    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg
        self.client = httpx.AsyncClient(
            headers={"User-Agent": cfg.user_agent, "Accept-Language": "vi,en;q=0.8"},
            follow_redirects=True,
            timeout=cfg.http_timeout_s,
        )
        self._limiters: dict[str, DomainLimiter] = {}
        self._robots: dict[str, RobotFileParser | None] = {}
        self._manifest: dict[str, dict] = {}
        self._mf_lock = asyncio.Lock()
        self._load_manifest()

    # ---------------- manifest ----------------
    def _load_manifest(self) -> None:
        p = self.cfg.manifest_path
        if p.exists():
            for line in p.read_text(encoding="utf8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._manifest[rec["url"]] = rec  # bản ghi sau cùng thắng

    async def _record(self, page: RawPage) -> None:
        async with self._mf_lock:
            rec = json.loads(page.model_dump_json())
            self._manifest[page.url] = rec
            self.cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cfg.manifest_path.open("a", encoding="utf8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def done(self, url: str) -> bool:
        rec = self._manifest.get(url)
        return bool(rec) and rec.get("status_code", 0) in (200, 404, 410, 999)

    # ---------------- politeness ----------------
    def limiter(self, domain: str, interval: float | None = None) -> DomainLimiter:
        if domain not in self._limiters:
            self._limiters[domain] = DomainLimiter(interval or self.cfg.min_interval_s, self.cfg.jitter_s)
        return self._limiters[domain]

    async def robots_allowed(self, url: str) -> bool:
        parts = urlparse(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            rp: RobotFileParser | None = RobotFileParser()
            try:
                await self.limiter(parts.netloc).wait()
                r = await self.client.get(f"{origin}/robots.txt")
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())  # type: ignore[union-attr]
                elif 400 <= r.status_code < 500:
                    rp = None  # không có robots => cho phép
                else:
                    rp.parse(["User-agent: *", "Disallow: /"])  # type: ignore[union-attr]
            except httpx.HTTPError:
                rp.parse(["User-agent: *", "Disallow: /"])  # type: ignore[union-attr]
            self._robots[origin] = rp
        rp = self._robots[origin]
        return True if rp is None else rp.can_fetch(self.cfg.user_agent, url)

    # ---------------- fetch ----------------
    async def _get(self, url: str, interval: float | None, headers: dict | None = None) -> httpx.Response:
        lim = self.limiter(urlparse(url).netloc, interval)
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.cfg.max_retries),
            wait=wait_exponential_jitter(initial=2, max=30),
            retry=retry_if_exception_type((httpx.TransportError, RetryableHTTP)),
            reraise=True,
        ):
            with attempt:
                await lim.wait()
                r = await self.client.get(url, headers=headers or {})
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RetryableHTTP(f"{r.status_code} {url}")
                return r
        raise RuntimeError("unreachable")

    async def fetch_text(self, url: str, interval: float | None = None) -> str | None:
        """Tải text không cache (dùng cho sitemap)."""
        if not await self.robots_allowed(url):
            logger.warning("robots.txt chặn: {}", url)
            return None
        try:
            r = await self._get(url, interval)
        except Exception as e:  # noqa: BLE001
            logger.warning("sitemap lỗi {}: {}", url, e)
            return None
        if r.status_code != 200:
            return None
        body = r.content
        if body[:2] == b"\x1f\x8b":
            body = gzip.decompress(body)
        return body.decode("utf8", "ignore")

    async def fetch_page(self, url: str, source: str, interval: float | None = None) -> RawPage:
        if self.done(url):
            return RawPage(**self._manifest[url])
        now = datetime.now(UTC)
        if not await self.robots_allowed(url):
            page = RawPage(url=url, source=source, fetched_at=now, status_code=999, error="blocked_by_robots")
            await self._record(page)
            return page
        try:
            r = await self._get(url, interval)
        except Exception as e:  # noqa: BLE001
            page = RawPage(url=url, source=source, fetched_at=now, status_code=0, error=str(e)[:200])
            await self._record(page)
            return page
        page = RawPage(
            url=url,
            source=source,
            fetched_at=now,
            status_code=r.status_code,
            etag=r.headers.get("etag"),
            last_modified=r.headers.get("last-modified"),
        )
        if r.status_code == 200:
            html = r.text
            page.content_hash = sha256_text(html)
            path = self.cfg.raw_dir / source / f"{url_hash(url)}.html.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wt", encoding="utf8") as f:
                f.write(html)
            page.raw_path = str(path.relative_to(self.cfg.data_dir))
        elif r.status_code in (401, 403):
            page.error = "access_denied_not_bypassed"
        await self._record(page)
        return page

    async def aclose(self) -> None:
        await self.client.aclose()


# ---------------- discovery ----------------
_LOC = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.S)


async def discover_urls(f: Fetcher, spec: SourceSpec, max_depth: int = 3) -> list[str]:
    """Đọc sitemap (đệ quy qua sitemapindex), lọc URL theo spec.url_ok."""
    seen: set[str] = set()
    out: list[str] = []

    async def walk(sm_url: str, depth: int) -> None:
        if sm_url in seen or depth > max_depth:
            return
        seen.add(sm_url)
        text = await f.fetch_text(sm_url, spec.min_interval_s)
        if not text:
            return
        locs = [u.replace("&amp;", "&") for u in _LOC.findall(text)]
        if "<sitemapindex" in text[:2000]:
            for child in locs:
                if spec.sitemap_ok(child):
                    await walk(child, depth + 1)
        else:
            out.extend(u for u in locs if spec.url_ok(u))

    for sm in spec.sitemaps:
        await walk(sm, 0)
    return list(dict.fromkeys(out))


async def crawl_source(
    f: Fetcher, spec: SourceSpec, limit: int | None = None, concurrency: int = 3, progress: Callable | None = None
) -> dict[str, int]:
    urls = await discover_urls(f, spec)
    logger.info("[{}] khám phá {} URL hợp lệ", spec.name, len(urls))
    todo = [u for u in urls if not f.done(u)]
    if limit:
        todo = todo[:limit]
    logger.info("[{}] cần cào {} URL (đã có cache {})", spec.name, len(todo), len(urls) - len(todo))
    sem = asyncio.Semaphore(concurrency)
    stats: dict[str, int] = {}

    async def one(u: str) -> None:
        async with sem:
            page = await f.fetch_page(u, spec.name, spec.min_interval_s)
            stats[str(page.status_code)] = stats.get(str(page.status_code), 0) + 1
            if progress:
                progress()

    await asyncio.gather(*(one(u) for u in todo))
    stats["discovered"] = len(urls)
    return stats


def iter_manifest(cfg: Settings = settings) -> Iterable[dict]:
    """Bản ghi manifest mới nhất cho mỗi URL, chỉ trang 200."""
    latest: dict[str, dict] = {}
    if cfg.manifest_path.exists():
        for line in cfg.manifest_path.read_text(encoding="utf8").splitlines():
            if line.strip():
                rec = json.loads(line)
                latest[rec["url"]] = rec
    return [r for r in latest.values() if r.get("status_code") == 200 and r.get("raw_path")]


def read_raw(rec: dict, cfg: Settings = settings) -> str:
    path: Path = cfg.data_dir / rec["raw_path"]
    with gzip.open(path, "rt", encoding="utf8") as f:
        return f.read()
