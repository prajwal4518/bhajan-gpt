"""Offline tests at the corpus pipeline fetcher seam (bhajan_gpt.fetcher)."""

from pathlib import Path

import pytest

from bhajan_gpt.corpus import Bhajan, CorpusStats, load_bhajans
from bhajan_gpt.fetcher import (
    FetchReport,
    build_corpus_from_snapshots,
    discover_bhajan_paths,
    fetch_snapshots,
    main,
    parse_bhajan_html,
    snapshot_filename,
)


class StubHttpClient:
    """In-memory boundary stub for HTTP GET requests (zero live network)."""

    def __init__(self, responses: dict[str, str | None]) -> None:
        self._responses = responses
        self.requested_urls: list[str] = []

    def get(self, url: str) -> str | None:
        self.requested_urls.append(url)
        return self._responses.get(url)


def test_fetch_snapshots_requires_valid_runtime_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fetcher rejects missing or non-HTTP base_url and resolves BHAJAN_SOURCE_BASE_URL."""
    monkeypatch.delenv("BHAJAN_SOURCE_BASE_URL", raising=False)
    client = StubHttpClient({})

    with pytest.raises(ValueError, match="base_url"):
        fetch_snapshots(
            ["/bhajan/1"],
            base_url=None,
            snapshot_dir=tmp_path,
            http_client=client,
            sleep=lambda _: None,
        )

    with pytest.raises(ValueError, match="http"):
        fetch_snapshots(
            ["/bhajan/1"],
            base_url="not-a-url",
            snapshot_dir=tmp_path,
            http_client=client,
            sleep=lambda _: None,
        )

    base = "https://example.invalid"
    monkeypatch.setenv("BHAJAN_SOURCE_BASE_URL", base)
    env_client = StubHttpClient(
        {
            f"{base}/robots.txt": None,
            f"{base}/bhajan/1": "<html><body>From env</body></html>",
        }
    )
    report = fetch_snapshots(
        [" /bhajan/1 "],
        base_url=None,
        snapshot_dir=tmp_path,
        delay_seconds=0.0,
        http_client=env_client,
        sleep=lambda _: None,
    )
    assert report.fetched == ("/bhajan/1",)


def test_fetch_snapshots_obeys_robots_txt_origin_and_crawl_delay(tmp_path: Path) -> None:
    """robots.txt is fetched at origin root, disallows blocked paths, and enforces Crawl-delay."""
    base = "https://example.invalid/archive"
    client = StubHttpClient(
        {
            "https://example.invalid/robots.txt": (
                "User-agent: *\nDisallow: /archive/private/\nCrawl-delay: 3\n"
            ),
            f"{base}/bhajan/1": "<html><body>Bhajan 1</body></html>",
            f"{base}/bhajan/2": "<html><body>Bhajan 2</body></html>",
            f"{base}/private/3": "<html><body>Secret</body></html>",
        }
    )
    delays: list[float] = []

    report = fetch_snapshots(
        ["/bhajan/1", "/private/3", "/bhajan/2"],
        base_url=base,
        snapshot_dir=tmp_path,
        delay_seconds=0.5,
        http_client=client,
        sleep=delays.append,
    )

    assert isinstance(report, FetchReport)
    assert report.fetched == ("/bhajan/1", "/bhajan/2")
    assert report.disallowed == ("/private/3",)
    assert report.skipped == ()
    assert f"{base}/private/3" not in client.requested_urls
    assert client.requested_urls[0] == "https://example.invalid/robots.txt"
    assert delays == [3.0, 3.0]
    assert not list(tmp_path.glob("*.tmp"))


def test_fetch_snapshots_handles_missing_robots_and_404_pages(tmp_path: Path) -> None:
    """Missing robots.txt allows polite fetching; HTTP 404 pages are recorded as missing."""
    base = "https://example.invalid"
    client = StubHttpClient(
        {
            f"{base}/robots.txt": None,
            f"{base}/bhajan/1": "<html><body>Found</body></html>",
            f"{base}/bhajan/404": None,
            f"{base}/bhajan/2": "<html><body>Also found</body></html>",
        }
    )
    delays: list[float] = []

    report = fetch_snapshots(
        ["/bhajan/1", "/bhajan/404", "/bhajan/2"],
        base_url=base,
        snapshot_dir=tmp_path,
        delay_seconds=0.75,
        http_client=client,
        sleep=delays.append,
    )

    assert report.fetched == ("/bhajan/1", "/bhajan/2")
    assert report.missing == ("/bhajan/404",)
    assert delays == [0.75, 0.75, 0.75]
    assert not (tmp_path / snapshot_filename("/bhajan/404")).exists()


def test_fetch_snapshots_skips_existing_snapshots_and_resumes_partial_runs(tmp_path: Path) -> None:
    """Re-running skips already-saved Raw Snapshots and fetches only missing pages."""
    base = "https://example.invalid"
    responses = {
        f"{base}/robots.txt": None,
        f"{base}/bhajan/1": "<html>1</html>",
        f"{base}/bhajan/2": "<html>2</html>",
        f"{base}/bhajan/3": "<html>3</html>",
    }

    fetch_snapshots(
        ["/bhajan/1", "/bhajan/2"],
        base_url=base,
        snapshot_dir=tmp_path,
        delay_seconds=0.5,
        http_client=StubHttpClient(responses),
        sleep=lambda _: None,
    )

    resume_client = StubHttpClient(responses)
    resume_delays: list[float] = []
    report = fetch_snapshots(
        ["/bhajan/1", "/bhajan/2", "/bhajan/3"],
        base_url=base,
        snapshot_dir=tmp_path,
        delay_seconds=0.5,
        http_client=resume_client,
        sleep=resume_delays.append,
    )

    assert report.skipped == ("/bhajan/1", "/bhajan/2")
    assert report.fetched == ("/bhajan/3",)
    assert resume_client.requested_urls == [f"{base}/robots.txt", f"{base}/bhajan/3"]
    assert resume_delays == [0.5]

    all_present_client = StubHttpClient(responses)
    report_all = fetch_snapshots(
        ["/bhajan/1", "/bhajan/2", "/bhajan/3"],
        base_url=base,
        snapshot_dir=tmp_path,
        delay_seconds=0.5,
        http_client=all_present_client,
        sleep=lambda _: None,
    )
    assert report_all.skipped == ("/bhajan/1", "/bhajan/2", "/bhajan/3")
    assert report_all.fetched == ()
    assert all_present_client.requested_urls == []


def test_snapshot_filename_avoids_path_collisions() -> None:
    """Distinct URL paths map to distinct Raw Snapshot filenames."""
    assert snapshot_filename("/bhajan/1") == "bhajan_1.html"
    assert snapshot_filename("/bhajan/1") != snapshot_filename("/bhajan_1")


def test_parse_bhajan_html_extracts_title_chorus_stanzas_language_and_nfc() -> None:
    """HTML Raw Snapshot extracts title, Chorus, Stanzas, <html lang>, and NFC Devanagari."""
    html = """
    <html lang="mr">
      <head><title>Ignored</title><style>.x { color: red; }</style></head>
      <body>
        <nav><a href="/home">होम</a></nav>
        <main>
          <div class="bhajan-details-container">
            <h2 class="bhajan-title">  \u095eकीर की बात  </h2>
            <div class="bhajan-text">
              <script>console.log("ignore");</script>
              <div>जागा हो मानवा एकतेचा मार्ग धरा ।\nसगळे मिळून गाऊ भजन ||धृ ||</div>
              <div>\u095eकीर बने जो मन से ।</div>
              <div>वही पाए सच्चा ज्ञान ||1||</div>
              <div>सेवा ही पूजा मानुनी ।</div>
              <div>चालत राहू दिनमान ||2||</div>
            </div>
          </div>
        </main>
      </body>
    </html>
    """

    bhajan = parse_bhajan_html(
        html,
        bhajan_id=1644,
        source_url="https://example.invalid/bhajan/1644",
    )

    assert isinstance(bhajan, Bhajan)
    assert bhajan.id == 1644
    assert bhajan.title == "\u092b\u093cकीर की बात"
    assert bhajan.chorus == "जागा हो मानवा एकतेचा मार्ग धरा ।\nसगळे मिळून गाऊ भजन ||धृ ||"
    assert bhajan.stanzas == (
        "\u092b\u093cकीर बने जो मन से ।\nवही पाए सच्चा ज्ञान ||1||",
        "सेवा ही पूजा मानुनी ।\nचालत राहू दिनमान ||2||",
    )
    assert bhajan.language == "marathi"


def test_parse_bhajan_html_handles_marked_chorus_with_unmarked_stanzas_and_h1_fallback() -> None:
    """Marked Chorus followed by unmarked Stanzas keeps each Stanza separate and supports <h1>."""
    html = """
    <html lang="hi"><body>
      <h1>   </h1>
      <h1>ग्राम प्रार्थना</h1>
      <div class="bhajan-text">
        <p>सत्य मार्ग चलो ||धृ||</p>
        <p>पहला कडवा एकतेचा ।</p>
        <p>दुसरा कडवा सेवेचा ॥
      </div>
    </body></html>
    """

    bhajan = parse_bhajan_html(
        html,
        bhajan_id=42,
        source_url="https://example.invalid/bhajan/42",
    )

    assert bhajan.title == "ग्राम प्रार्थना"
    assert bhajan.chorus == "सत्य मार्ग चलो ||धृ||"
    assert bhajan.stanzas == ("पहला कडवा एकतेचा ।", "दुसरा कडवा सेवेचा ॥")
    assert bhajan.language == "hindi"


def test_parse_bhajan_html_handles_bhajan_without_chorus_marker() -> None:
    """Pages without a Chorus marker keep chorus=None and preserve plain Stanzas."""
    html = """
    <html lang="en"><body>
      <h2 class="bhajan-title">ग्राम प्रार्थना</h2>
      <div class="bhajan-text">
        <p>सगळे मिळून गाऊ आहे नाही ।</p>
        <p>तुकड्यादास म्हणे सेवा ॥</p>
      </div>
    </body></html>
    """

    bhajan = parse_bhajan_html(
        html,
        bhajan_id=43,
        source_url="https://example.invalid/bhajan/43",
    )

    assert bhajan.chorus is None
    assert bhajan.stanzas == ("सगळे मिळून गाऊ आहे नाही ।", "तुकड्यादास म्हणे सेवा ॥")
    assert bhajan.language == "marathi"


def test_fetched_raw_snapshots_flow_into_normalized_corpus_and_stats(tmp_path: Path) -> None:
    """End-to-end: fetched Raw Snapshots emit a reloadable NFC Bhajan Corpus and CorpusStats."""
    base = "https://example.invalid"
    client = StubHttpClient(
        {
            f"{base}/robots.txt": None,
            f"{base}/bhajan/2": (
                "<html lang='hi'><body><h2 class='bhajan-title'>सेवा</h2>"
                "<div class='bhajan-text'><p>\u095eकीर</p></div></body></html>"
            ),
            f"{base}/bhajan/1": (
                "<html lang='mr'><body><h2 class='bhajan-title'>एकता</h2>"
                "<div class='bhajan-text'><div>साथ ||धृ||</div>"
                "<div>प्रेम ||1||</div></div></body></html>"
            ),
        }
    )
    raw_dir = tmp_path / "raw"
    corpus_path = tmp_path / "processed" / "bhajans.jsonl"

    with pytest.raises(FileNotFoundError):
        build_corpus_from_snapshots(raw_dir, base_url=base, output_path=corpus_path)

    fetch_snapshots(
        ["/bhajan/2", "/bhajan/1"],
        base_url=base,
        snapshot_dir=raw_dir,
        delay_seconds=0.0,
        http_client=client,
        sleep=lambda _: None,
    )

    stats = build_corpus_from_snapshots(raw_dir, base_url=base, output_path=corpus_path)

    assert isinstance(stats, CorpusStats)
    assert stats.total_bhajans == 2
    assert stats.total_chars == 34
    assert stats.language_counts == {"marathi": 1, "hindi": 1}
    assert stats.warnings == ()

    reloaded = load_bhajans(corpus_path)
    assert [b.id for b in reloaded] == [1, 2]
    assert reloaded[0].source_url == f"{base}/bhajan/1"
    assert reloaded[0].chorus == "साथ ||धृ||"
    assert reloaded[1].stanzas == ("\u092b\u093cकीर",)


def test_fetcher_cli_runs_end_to_end_offline(tmp_path: Path) -> None:
    """CLI entrypoint fetches Raw Snapshots and writes the normalized Bhajan Corpus."""
    base = "https://example.invalid"
    client = StubHttpClient(
        {
            f"{base}/robots.txt": None,
            f"{base}/bhajan/1": (
                "<html lang='mr'><body><h2 class='bhajan-title'>एकता</h2>"
                "<div class='bhajan-text'><p>प्रेम</p></div></body></html>"
            ),
        }
    )
    snapshot_dir = tmp_path / "raw"
    corpus_path = tmp_path / "processed" / "bhajans.jsonl"

    exit_code = main(
        [
            "--base-url",
            base,
            "--snapshot-dir",
            str(snapshot_dir),
            "--output",
            str(corpus_path),
            "--delay",
            "0",
            "--paths",
            "/bhajan/1",
        ],
        http_client=client,
        sleep=lambda _: None,
    )

    assert exit_code == 0
    reloaded = load_bhajans(corpus_path)
    assert len(reloaded) == 1
    assert reloaded[0].title == "एकता"


def test_discover_bhajan_paths_walks_pagination_politely_and_deduplicates() -> None:
    """Index discovery follows ?page= links without loops, deduplicates IDs, and honors delay."""
    base = "https://example.invalid"
    client = StubHttpClient(
        {
            f"{base}/robots.txt": None,
            f"{base}/bhajan": (
                "<html><body>"
                "<a href='/bhajan/10'>A</a><a href='/bhajan/20'>B</a>"
                "<a href='/bhajan/10'>Dup</a>"
                "<a href='https://other.invalid/yourpage'>Social</a>"
                "<a href='/bhajan?page=2'>Next</a>"
                "</body></html>"
            ),
            f"{base}/bhajan?page=2": (
                "<html><body>"
                "<a href='/bhajan/30'>C</a>"
                "<a href='/bhajan?page=1'>Prev</a>"
                "<a href='/bhajan?page=3'>Next</a>"
                "</body></html>"
            ),
            f"{base}/bhajan?page=3": (
                "<html><body>"
                "<a href='/bhajan/40'>D</a>"
                "<a href='/bhajan?page=2'>Prev</a>"
                "</body></html>"
            ),
        }
    )

    capped_delays: list[float] = []
    capped = discover_bhajan_paths(
        base_url=base,
        max_pages=2,
        delay_seconds=0.5,
        http_client=client,
        sleep=capped_delays.append,
    )
    assert capped == ["/bhajan/10", "/bhajan/20", "/bhajan/30"]
    assert capped_delays == [0.5, 0.5]

    all_paths = discover_bhajan_paths(
        base_url=base,
        delay_seconds=0.0,
        http_client=StubHttpClient(client._responses),
        sleep=lambda _: None,
    )
    assert all_paths == ["/bhajan/10", "/bhajan/20", "/bhajan/30", "/bhajan/40"]


def test_discover_bhajan_paths_obeys_robots_txt_disallow() -> None:
    """Index discovery returns empty list without fetching when index path is disallowed."""
    base = "https://example.invalid"
    client = StubHttpClient(
        {
            f"{base}/robots.txt": "User-agent: *\nDisallow: /bhajan\n",
            f"{base}/bhajan": "<html><a href='/bhajan/1'>X</a></html>",
        }
    )

    paths = discover_bhajan_paths(
        base_url=base,
        delay_seconds=0.0,
        http_client=client,
        sleep=lambda _: None,
    )

    assert paths == []
    assert f"{base}/bhajan" not in client.requested_urls


def test_build_corpus_skips_empty_soft_404_snapshots(tmp_path: Path) -> None:
    """Empty soft-404 Raw Snapshots (no title, chorus, or stanzas) are excluded from the corpus."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "bhajan_1.html").write_text("Bhajan not found", encoding="utf-8")
    (raw_dir / "bhajan_6.html").write_text(
        "<html lang='mr'><body><h2 class='bhajan-title'>एकता</h2>"
        "<div class='bhajan-text'><p>सगळे मिळून राहू ॥</p></div></body></html>",
        encoding="utf-8",
    )
    corpus_path = tmp_path / "processed" / "bhajans.jsonl"

    stats = build_corpus_from_snapshots(
        raw_dir, base_url="https://example.invalid", output_path=corpus_path
    )

    assert stats.total_bhajans == 1
    assert stats.warnings == ()
    reloaded = load_bhajans(corpus_path)
    assert [b.id for b in reloaded] == [6]


def test_fetcher_cli_from_index_discovers_fetches_and_builds_corpus(tmp_path: Path) -> None:
    """CLI --from-index discovers real Bhajan paths from index pages and builds the corpus."""
    base = "https://example.invalid"
    client = StubHttpClient(
        {
            f"{base}/robots.txt": None,
            f"{base}/bhajan": (
                "<html><body><a href='/bhajan/10'>A</a>"
                "<a href='/bhajan/20'>B</a>"
                "<a href='/bhajan?page=2'>Next</a></body></html>"
            ),
            f"{base}/bhajan/10": (
                "<html lang='mr'><body><h2 class='bhajan-title'>एकता</h2>"
                "<div class='bhajan-text'><p>प्रेम</p></div></body></html>"
            ),
            f"{base}/bhajan/20": (
                "<html lang='hi'><body><h2 class='bhajan-title'>सेवा</h2>"
                "<div class='bhajan-text'><p>सत्य</p></div></body></html>"
            ),
        }
    )
    snapshot_dir = tmp_path / "raw"
    corpus_path = tmp_path / "processed" / "bhajans.jsonl"

    exit_code = main(
        [
            "--base-url",
            base,
            "--snapshot-dir",
            str(snapshot_dir),
            "--output",
            str(corpus_path),
            "--delay",
            "0",
            "--from-index",
            "--max-pages",
            "1",
        ],
        http_client=client,
        sleep=lambda _: None,
    )

    assert exit_code == 0
    reloaded = load_bhajans(corpus_path)
    assert [b.id for b in reloaded] == [10, 20]
