"""Polite, resumable Raw Snapshot fetcher, HTML extractor, and CLI."""

from __future__ import annotations

import argparse
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol
from urllib.robotparser import RobotFileParser

from bhajan_gpt.corpus import (
    Bhajan,
    CorpusStats,
    Language,
    detect_language,
    normalize_bhajan,
    save_bhajans,
    summarize_corpus,
)

DEFAULT_USER_AGENT = "bhajan-gpt-learner/0.1"
BASE_URL_ENV_VAR = "BHAJAN_SOURCE_BASE_URL"

_CHORUS_MARKER_RE = re.compile(r"(?:\|\||॥)\s*(?:धृ\.?|टेक\.?)\s*(?:\|\||॥)")
_STANZA_MARKER_RE = re.compile(r"(?:\|\||॥)\s*[0-9०-९]+\s*(?:\|\||॥)")
_BHAJAN_PATH_RE = re.compile(r"^bhajan/(\d+)$")
_SNAPSHOT_ID_RE = re.compile(r"^bhajan_(\d+)\.html$")

_LINE_BREAK_TAGS = frozenset({"div", "p", "br", "li"})
_SKIP_TAGS = frozenset({"script", "style"})
_TITLE_TAGS = frozenset({"h1", "h2"})
_HTML_LANG_MAP: dict[str, Language] = {"mr": "marathi", "hi": "hindi"}


class HttpClient(Protocol):
    """Minimal HTTP GET boundary so tests can inject an offline transport stub."""

    def get(self, url: str) -> str | None:
        """Return response body text, or None if the resource returns HTTP 404."""


class UrllibHttpClient:
    """Standard-library HTTP client with explicit User-Agent and timeout."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT, timeout: float = 15.0) -> None:
        self._user_agent = user_agent
        self._timeout = timeout

    def get(self, url: str) -> str | None:
        request = urllib.request.Request(url, headers={"User-Agent": self._user_agent})
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise


@dataclass(frozen=True)
class FetchReport:
    """Outcome summary for a Raw Snapshot fetch run."""

    fetched: tuple[str, ...]
    skipped: tuple[str, ...]
    disallowed: tuple[str, ...]
    missing: tuple[str, ...]


def resolve_base_url(base_url: str | None) -> str:
    """Resolve and validate the runtime source base URL without hardcoding any domain."""
    candidate = base_url if base_url is not None else os.environ.get(BASE_URL_ENV_VAR, "")
    cleaned = candidate.strip().rstrip("/")
    if not cleaned:
        raise ValueError(
            f"A source base_url is required (pass base_url or set {BASE_URL_ENV_VAR})."
        )
    parts = urllib.parse.urlsplit(cleaned)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"base_url must be a valid http(s) URL, got {cleaned!r}")
    return cleaned


def snapshot_filename(path: str) -> str:
    """Map a URL path to a collision-free Raw Snapshot filename."""
    normalized = path.strip().strip("/")
    bhajan_match = _BHAJAN_PATH_RE.match(normalized)
    if bhajan_match:
        return f"bhajan_{bhajan_match.group(1)}.html"
    encoded = urllib.parse.quote(normalized or "index", safe="")
    return f"page_{encoded}.html"


def _robots_url(base_url: str) -> str:
    parts = urllib.parse.urlsplit(base_url)
    return f"{parts.scheme}://{parts.netloc}/robots.txt"


def _load_robots(base_url: str, http_client: HttpClient) -> RobotFileParser:
    parser = RobotFileParser()
    try:
        robots_text = http_client.get(_robots_url(base_url))
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403}:
            parser.disallow_all = True
            return parser
        raise

    if robots_text is None:
        parser.allow_all = True
    else:
        parser.parse(robots_text.splitlines())
    return parser


def _write_atomic(dest: Path, content: str) -> None:
    tmp_path = dest.with_suffix(".html.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, dest)


def fetch_snapshots(
    paths: Sequence[str],
    *,
    base_url: str | None = None,
    snapshot_dir: Path | str,
    delay_seconds: float = 1.0,
    user_agent: str = DEFAULT_USER_AGENT,
    http_client: HttpClient | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> FetchReport:
    """Politely fetch and save unmodified Raw Snapshots under snapshot_dir."""
    if delay_seconds < 0:
        raise ValueError(f"delay_seconds must be non-negative, got {delay_seconds}")

    resolved_base = resolve_base_url(base_url)
    client = http_client or UrllibHttpClient(user_agent=user_agent)
    out_dir = Path(snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    robots: RobotFileParser | None = None
    effective_delay = delay_seconds
    live_requests = 0

    fetched: list[str] = []
    skipped: list[str] = []
    disallowed: list[str] = []
    missing: list[str] = []

    for raw_path in paths:
        path = "/" + raw_path.strip().lstrip("/")
        dest = out_dir / snapshot_filename(path)

        if dest.exists():
            skipped.append(path)
            continue

        if robots is None:
            robots = _load_robots(resolved_base, client)
            live_requests += 1
            crawl_delay = robots.crawl_delay(user_agent)
            if crawl_delay is not None:
                effective_delay = max(delay_seconds, float(crawl_delay))

        url = f"{resolved_base}{path}"
        if not robots.can_fetch(user_agent, url):
            disallowed.append(path)
            continue

        if live_requests > 0 and effective_delay > 0:
            sleep(effective_delay)
        live_requests += 1

        body = client.get(url)
        if body is None:
            missing.append(path)
            continue

        _write_atomic(dest, body)
        fetched.append(path)

    return FetchReport(
        fetched=tuple(fetched),
        skipped=tuple(skipped),
        disallowed=tuple(disallowed),
        missing=tuple(missing),
    )


class _IndexLinkExtractor(HTMLParser):
    """Extract Bhajan detail paths and relative pagination links from an index page."""

    def __init__(self, index_path: str) -> None:
        super().__init__()
        self._index_path = "/" + index_path.strip().lstrip("/")
        self.bhajan_paths: list[str] = []
        self.page_links: list[tuple[int, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = (dict(attrs).get("href") or "").strip()
        if not href:
            return
        parts = urllib.parse.urlsplit(href)
        if parts.scheme or parts.netloc:
            return

        clean_path = parts.path.strip().strip("/")
        bhajan_match = _BHAJAN_PATH_RE.match(clean_path)
        if bhajan_match:
            self.bhajan_paths.append(f"/bhajan/{bhajan_match.group(1)}")
            return

        if "/" + clean_path == self._index_path and parts.query:
            params = urllib.parse.parse_qs(parts.query)
            page_vals = params.get("page")
            if page_vals and page_vals[0].isdigit():
                page_num = int(page_vals[0])
                self.page_links.append((page_num, f"{self._index_path}?page={page_num}"))


def discover_bhajan_paths(
    *,
    base_url: str | None = None,
    start_path: str = "/bhajan",
    max_pages: int | None = None,
    delay_seconds: float = 1.0,
    user_agent: str = DEFAULT_USER_AGENT,
    http_client: HttpClient | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Politely walk paginated index pages and return deduplicated /bhajan/<id> paths."""
    if delay_seconds < 0:
        raise ValueError(f"delay_seconds must be non-negative, got {delay_seconds}")
    if max_pages is not None and max_pages < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages}")

    resolved_base = resolve_base_url(base_url)
    client = http_client or UrllibHttpClient(user_agent=user_agent)

    robots = _load_robots(resolved_base, client)
    effective_delay = delay_seconds
    crawl_delay = robots.crawl_delay(user_agent)
    if crawl_delay is not None:
        effective_delay = max(delay_seconds, float(crawl_delay))

    index_base = "/" + start_path.strip().lstrip("/")
    current_path: str | None = index_base
    current_page_num = 1
    visited_pages: set[str] = set()
    discovered: list[str] = []
    seen_bhajans: set[str] = set()
    pages_fetched = 0

    while current_path is not None and current_path not in visited_pages:
        if max_pages is not None and pages_fetched >= max_pages:
            break

        url = f"{resolved_base}{current_path}"
        if not robots.can_fetch(user_agent, url):
            break

        if effective_delay > 0:
            sleep(effective_delay)

        visited_pages.add(current_path)
        body = client.get(url)
        if body is None:
            break
        pages_fetched += 1

        extractor = _IndexLinkExtractor(index_base)
        extractor.feed(body)
        extractor.close()

        for bhajan_path in extractor.bhajan_paths:
            if bhajan_path not in seen_bhajans:
                seen_bhajans.add(bhajan_path)
                discovered.append(bhajan_path)

        next_candidates = sorted(
            (num, link)
            for num, link in extractor.page_links
            if num > current_page_num and link not in visited_pages
        )
        if next_candidates:
            current_page_num, current_path = next_candidates[0]
        else:
            current_path = None

    return discovered


class _BhajanHtmlExtractor(HTMLParser):
    """Extract title, language hint, and ordered body lines from an HTML Raw Snapshot."""

    def __init__(self) -> None:
        super().__init__()
        self._title_parts: list[str] = []
        self._fallback_h1_parts: list[str] = []
        self._has_nonempty_h1 = False
        self.lines: list[str] = []
        self.detected_language: Language = "unknown"
        self._in_title = False
        self._in_h1 = False
        self._body_depth = 0
        self._skip_depth = 0
        self._current_line: list[str] = []

    @property
    def title(self) -> str:
        return "".join(self._title_parts or self._fallback_h1_parts)

    def _flush_line(self) -> None:
        if not self._current_line:
            return
        raw_chunk = "".join(self._current_line)
        self._current_line.clear()
        for segment in raw_chunk.splitlines():
            text = " ".join(segment.split())
            if text:
                self.lines.append(text)

    def close(self) -> None:
        super().close()
        self._flush_line()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return

        attr_map = dict(attrs)
        if tag == "html" and attr_map.get("lang"):
            code = attr_map["lang"].strip().lower().split("-")[0]
            self.detected_language = _HTML_LANG_MAP.get(code, "unknown")

        classes = set((attr_map.get("class") or "").split())

        if tag in _TITLE_TAGS and "bhajan-title" in classes:
            self._in_title = True
        elif tag == "h1" and not self._has_nonempty_h1:
            self._in_h1 = True

        if self._body_depth > 0:
            if tag in _LINE_BREAK_TAGS:
                self._flush_line()
            if tag == "div":
                self._body_depth += 1
        elif tag == "div" and "bhajan-text" in classes:
            self._body_depth = 1

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if tag in _TITLE_TAGS and self._in_title:
            self._in_title = False
        if tag == "h1" and self._in_h1:
            self._in_h1 = False
            if "".join(self._fallback_h1_parts).strip():
                self._has_nonempty_h1 = True
            else:
                self._fallback_h1_parts.clear()

        if self._body_depth > 0:
            if tag in _LINE_BREAK_TAGS:
                self._flush_line()
            if tag == "div":
                self._body_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
        elif self._in_h1:
            self._fallback_h1_parts.append(data)
        elif self._body_depth > 0:
            self._current_line.append(data)


def _group_chorus_and_stanzas(lines: Sequence[str]) -> tuple[str | None, list[str]]:
    chorus: str | None = None
    remaining = list(lines)

    for idx, line in enumerate(remaining):
        if _CHORUS_MARKER_RE.search(line):
            chorus = "\n".join(remaining[: idx + 1])
            remaining = remaining[idx + 1 :]
            break

    has_stanza_markers = any(_STANZA_MARKER_RE.search(line) for line in remaining)
    if not has_stanza_markers:
        return chorus, remaining

    stanzas: list[str] = []
    buffer: list[str] = []
    for line in remaining:
        buffer.append(line)
        if _STANZA_MARKER_RE.search(line):
            stanzas.append("\n".join(buffer))
            buffer.clear()

    if buffer:
        stanzas.append("\n".join(buffer))
    return chorus, stanzas


def parse_bhajan_html(
    html: str,
    *,
    bhajan_id: int,
    source_url: str,
    language: Language = "unknown",
) -> Bhajan:
    """Extract and NFC-normalize a typed Bhajan from an HTML Raw Snapshot."""
    extractor = _BhajanHtmlExtractor()
    extractor.feed(html)
    extractor.close()

    chorus, stanzas = _group_chorus_and_stanzas(extractor.lines)
    if language != "unknown":
        resolved_lang: Language = language
    elif extractor.detected_language != "unknown":
        resolved_lang = extractor.detected_language
    else:
        combined = " ".join([extractor.title, chorus or "", *stanzas])
        resolved_lang = detect_language(combined)

    return normalize_bhajan(
        {
            "id": bhajan_id,
            "source_url": source_url,
            "title": extractor.title,
            "chorus": chorus,
            "stanzas": stanzas,
            "language": resolved_lang,
        }
    )


def build_corpus_from_snapshots(
    snapshot_dir: Path | str,
    *,
    base_url: str | None = None,
    output_path: Path | str,
) -> CorpusStats:
    """Parse saved Raw Snapshots into a normalized JSONL Bhajan Corpus and return CorpusStats."""
    resolved_base = resolve_base_url(base_url)
    out_dir = Path(snapshot_dir)
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Raw Snapshot directory does not exist: {out_dir}")

    matched: list[tuple[int, Path]] = []
    for file_path in out_dir.glob("*.html"):
        match = _SNAPSHOT_ID_RE.match(file_path.name)
        if match:
            matched.append((int(match.group(1)), file_path))
    matched.sort(key=lambda item: item[0])

    bhajans = [
        bhajan
        for bhajan_id, file_path in matched
        if (
            bhajan := parse_bhajan_html(
                file_path.read_text(encoding="utf-8"),
                bhajan_id=bhajan_id,
                source_url=f"{resolved_base}/bhajan/{bhajan_id}",
            )
        )
        and (bhajan.title or bhajan.chorus is not None or bhajan.stanzas)
    ]

    save_bhajans(bhajans, output_path)
    return summarize_corpus(bhajans)


def main(
    argv: Sequence[str] | None = None,
    *,
    http_client: HttpClient | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """CLI entrypoint: fetch Raw Snapshots politely and build the local Bhajan Corpus."""
    parser = argparse.ArgumentParser(
        prog="python -m bhajan_gpt.fetcher",
        description="Politely fetch Raw Snapshots and build a local normalized Bhajan Corpus.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"Source site base URL (defaults to ${BASE_URL_ENV_VAR}).",
    )
    parser.add_argument(
        "--snapshot-dir",
        default="data/raw",
        help="Directory for unmodified Raw Snapshots (gitignored).",
    )
    parser.add_argument(
        "--output",
        default="data/processed/bhajans.jsonl",
        help="Output JSONL path for the normalized Bhajan Corpus (gitignored).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Minimum politeness delay in seconds between live requests.",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        default=None,
        help="Explicit URL paths to fetch (e.g. /bhajan/1 /bhajan/2).",
    )
    parser.add_argument(
        "--id-range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        default=None,
        help="Inclusive numeric Bhajan ID range to fetch as /bhajan/<id>.",
    )
    parser.add_argument(
        "--from-index",
        action="store_true",
        help="Discover real /bhajan/<id> paths by walking paginated /bhajan index pages.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional cap on number of index pages to walk with --from-index.",
    )
    args = parser.parse_args(argv)

    paths: list[str] = list(args.paths or [])
    if args.from_index:
        discovered = discover_bhajan_paths(
            base_url=args.base_url,
            max_pages=args.max_pages,
            delay_seconds=args.delay,
            http_client=http_client,
            sleep=sleep,
        )
        print(f"Index discovery complete: discovered={len(discovered)} Bhajan paths")
        paths.extend(discovered)
    if args.id_range is not None:
        start, end = args.id_range
        paths.extend(f"/bhajan/{i}" for i in range(start, end + 1))

    if paths:
        report = fetch_snapshots(
            paths,
            base_url=args.base_url,
            snapshot_dir=args.snapshot_dir,
            delay_seconds=args.delay,
            http_client=http_client,
            sleep=sleep,
        )
        print(
            f"Fetch complete: fetched={len(report.fetched)} skipped={len(report.skipped)} "
            f"disallowed={len(report.disallowed)} missing={len(report.missing)}"
        )

    stats = build_corpus_from_snapshots(
        args.snapshot_dir,
        base_url=args.base_url,
        output_path=args.output,
    )
    print(
        f"Bhajan Corpus built: total_bhajans={stats.total_bhajans} "
        f"total_chars={stats.total_chars} languages={stats.language_counts} "
        f"warnings={len(stats.warnings)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
