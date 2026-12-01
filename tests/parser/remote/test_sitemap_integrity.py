"""Acceptance tests for truncated/corrupt sitemap discovery.

A truncated gzip sitemap can still yield decompressed prefix bytes (the gzip
trailer with its CRC32 and size is missing, so ``zlib`` returns the decoded
XML without raising and ``eof`` stays false), and a half-written XML
document yields the entries parsed before the break. Treating either as a
complete discovery makes a Website sync replace the source's page set with
the prefix and delete the pages the missing tail listed.

These tests pin the fix:

* a gzip whose tail is cut is rejected (end-of-stream and checksum verified);
* a gzip with a bad CRC is rejected;
* XML that stops mid-document contributes none of its prefix entries;
* when two sitemaps are given, the good one's URLs survive and the bad one's
  do not (and the bad file's staged keys cannot suppress the good file's);
* a normal large sitemap, plain or gzipped, is read whole;
* at the Website-loader level a sole corrupt sitemap sends Automatic discovery
  to the link crawl, which recovers the site's pages;
* a good sitemap beside a corrupt one keeps the good results and reports the
  bad file.
"""

import gzip
from unittest.mock import MagicMock, patch

import pytest
import requests

from docsgpt.parser.remote.sitemap_loader import SitemapLoader, _gunzip
from docsgpt.parser.remote.website_loader import WebsiteLoader

NS = "http://www.sitemaps.org/schemas/sitemap/0.9"


def urlset(*pages: str) -> bytes:
    locs = "".join(f"<url><loc>{p}</loc></url>" for p in pages)
    return f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="{NS}">{locs}</urlset>'.encode()


def robots(*sitemaps: str) -> tuple:
    return "text/plain", "User-agent: *\nAllow: /\n" + "".join(f"Sitemap: {s}\n" for s in sitemaps)


def page(title: str, links=()) -> tuple:
    anchors = "".join(f"<p><a href='{href}'>{href}</a></p>" for href in links)
    body = f"{title} has real content about the product, written out in a full sentence."
    html = (
        f"<html><head><title>{title}</title></head><body><main><h1>{title}</h1>"
        f"<p>{body}</p>{anchors}</main></body></html>"
    )
    return "text/html; charset=utf-8", html


def serve_map(sites: dict):
    """Patch ``sitemap_loader.fetch_page`` from a URL -> body map (XML/gzip bytes)."""

    def fake(url, *_, **__):
        body = sites[url]
        response = MagicMock()
        response.headers = {"Content-Type": "application/xml"}
        response.url = url
        response.content = body
        response.raise_for_status.return_value = None
        return response

    return MagicMock(side_effect=fake)


class FakeWeb:
    """The ``pinned_fetch_bytes`` contract: URL -> (content_type, body); unknown is 404."""

    def __init__(self, sites: dict):
        self.sites = sites
        self.fetched = []

    def __call__(self, url, *, max_bytes, headers=None, timeout=10.0, allow_redirects=False, truncate=False):
        self.fetched.append(url)
        response = requests.Response()
        response.url = url
        response.reason = "Not Found"
        if url not in self.sites:
            response.status_code = 404
            return b"", response
        content_type, body = self.sites[url]
        content = body if isinstance(body, bytes) else body.encode()
        if len(content) > max_bytes and not truncate:
            raise AssertionError(f"body for {url} exceeds the {max_bytes}-byte cap in the test fake")
        response.status_code = 200
        response.headers["Content-Type"] = content_type
        return content, response


@pytest.fixture
def web():
    """Patch the shared pinned fetch and the SSRF DNS check."""
    patches = []

    def install(sites):
        fake = FakeWeb(sites)
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr("docsgpt.parser.remote.page_content.pinned_fetch_bytes", fake)
        monkeypatch.setattr("docsgpt.core.url_validation.resolve_hostname", lambda host: "93.184.216.34")
        patches.append(monkeypatch)
        return fake

    yield install
    for monkeypatch in patches:
        monkeypatch.undo()


def sources(docs) -> list:
    return [doc.extra_info["source"] for doc in docs]


@pytest.mark.unit
class TestGzipIntegrity:
    def test_a_complete_gzip_is_accepted(self):
        xml = urlset("https://x.io/p0", "https://x.io/p1")
        assert _gunzip(gzip.compress(xml), "https://x.io/sitemap.xml.gz") == xml

    def test_garbage_is_rejected(self):
        assert _gunzip(b"not a gzip stream at all", "https://x.io/sitemap.xml.gz") is None
        assert _gunzip(b"\x1f\x8b\x08\x00\x00\x00\x00\x00", "https://x.io/sitemap.xml.gz") is None

    @pytest.mark.parametrize("cut", [1, 8, 16, 64])
    def test_a_truncated_gzip_tail_is_rejected(self, cut):
        # The full XML compresses to a member ending in the 8-byte CRC/size
        # trailer. Cutting the tail leaves zlib with decoded bytes but no
        # end-of-stream / checksum verification.
        xml = urlset(*[f"https://x.io/sm/{i}" for i in range(24)])
        truncated = gzip.compress(xml)[:-cut]

        assert _gunzip(truncated, "https://x.io/sitemap.xml.gz") is None

        url = "https://x.io/sitemap.xml.gz"
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map({url: truncated})):
            loader = SitemapLoader()
            assert loader.collect_urls([url]) == []
        assert url in loader.corrupt_sitemaps

    def test_a_bad_crc_is_rejected(self):
        xml = urlset(*[f"https://x.io/sm/{i}" for i in range(24)])
        bad = bytearray(gzip.compress(xml))
        bad[-8] ^= 0xFF  # flip the low byte of the CRC32 trailer

        assert _gunzip(bytes(bad), "https://x.io/sitemap.xml.gz") is None

        url = "https://x.io/sitemap.xml.gz"
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map({url: bytes(bad)})):
            loader = SitemapLoader()
            assert loader.collect_urls([url]) == []
        assert url in loader.corrupt_sitemaps


@pytest.mark.unit
class TestHalfXml:
    def test_a_truncated_xml_document_commits_nothing(self):
        full = urlset(*[f"https://x.io/p{i}" for i in range(12)])
        # All twelve <url> entries closed, but the </urlset> root close and
        # the end of the document are missing: expat raises "no element found".
        half = full[: full.index(b"</urlset>")]
        assert half.count(b"<url>") == 12

        loader = SitemapLoader()
        assert loader._parse_sitemap(half) == []

        url = "https://x.io/sitemap.xml"
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map({url: half})):
            walker = SitemapLoader()
            assert walker.collect_urls([url]) == []
        assert url in walker.corrupt_sitemaps

    def test_a_mid_entry_truncation_commits_nothing(self):
        half = (
            b'<?xml version="1.0"?><urlset xmlns="' + NS.encode() + b'">'
            + b"<url><loc>https://x.io/p0</loc></url>"
            + b"<url><loc>https://x.io/p1</loc></url>"
            + b"<url><loc>https://x.io/p2"
        )
        assert SitemapLoader()._parse_sitemap(half) == []

    def test_half_xml_inside_a_valid_gzip_is_still_discarded(self):
        # The gzip member itself is complete and its CRC valid (the server
        # compressed a document it had already truncated), so gunzip passes
        # but the XML read must still refuse the prefix.
        half = urlset(*[f"https://x.io/p{i}" for i in range(8)])
        half = half[: half.index(b"</urlset>")]
        gz = gzip.compress(half)
        assert _gunzip(gz, "https://x.io/sitemap.xml.gz") == half

        url = "https://x.io/sitemap.xml.gz"
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map({url: gz})):
            loader = SitemapLoader()
            assert loader.collect_urls([url]) == []
        assert loader.corrupt_sitemaps == [url]


@pytest.mark.unit
class TestOneGoodOneBad:
    def test_two_top_level_sitemaps_keep_only_the_good(self):
        bad_url = "https://x.io/bad.xml.gz"
        good_url = "https://x.io/good.xml"
        bad_xml = urlset(*[f"https://x.io/bad/{i}" for i in range(10)])
        bad_bytes = gzip.compress(bad_xml)[:-8]  # trailer cut: decodes whole, unverified
        good_xml = urlset("https://x.io/good/a", "https://x.io/good/b")

        sites = {bad_url: bad_bytes, good_url: good_xml}
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map(sites)):
            loader = SitemapLoader()
            assert loader.collect_urls([bad_url, good_url]) == [
                "https://x.io/good/a",
                "https://x.io/good/b",
            ]
        assert loader.corrupt_sitemaps == [bad_url]

        # The other order gives the same committed set.
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map(sites)):
            reversed_loader = SitemapLoader()
            assert reversed_loader.collect_urls([good_url, bad_url]) == [
                "https://x.io/good/a",
                "https://x.io/good/b",
            ]
        assert reversed_loader.corrupt_sitemaps == [bad_url]

    def test_a_bad_child_of_an_index_does_not_drop_the_good_child(self):
        index_url = "https://x.io/index.xml"
        bad_child = "https://x.io/bad-child.xml"
        good_child = "https://x.io/good-child.xml"
        index_xml = (
            f'<?xml version="1.0"?><sitemapindex xmlns="{NS}">'
            f"<sitemap><loc>{bad_child}</loc></sitemap>"
            f"<sitemap><loc>{good_child}</loc></sitemap>"
            "</sitemapindex>"
        ).encode()
        # Half XML in the bad child: its prefix entries must not be committed.
        bad_xml = urlset(*[f"https://x.io/bc/{i}" for i in range(6)])
        bad_half = bad_xml[: bad_xml.index(b"</urlset>")]
        good_xml = urlset("https://x.io/gc/ok")

        sites = {index_url: index_xml, bad_child: bad_half, good_child: good_xml}
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map(sites)):
            loader = SitemapLoader()
            assert loader.collect_urls([index_url]) == ["https://x.io/gc/ok"]
        assert loader.corrupt_sitemaps == [bad_child]

    def test_a_broken_file_staged_keys_do_not_suppress_a_later_good_file(self):
        # The broken file's last complete entry is /shared; if its dedupe keys
        # were merged into the walk-wide set before the parse failed, the good
        # sitemap listing the same page would drop it as a duplicate.
        bad_url = "https://x.io/bad.xml"
        good_url = "https://x.io/good.xml"
        bad_half = (
            f'<?xml version="1.0"?><urlset xmlns="{NS}">'
            + "".join(f"<url><loc>https://x.io/bad/{i}</loc></url>" for i in range(4))
            + "<url><loc>https://x.io/shared</loc></url>"
            # no closing </urlset>: truncated
        ).encode()
        good_xml = urlset("https://x.io/shared", "https://x.io/good")

        sites = {bad_url: bad_half, good_url: good_xml}
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map(sites)):
            loader = SitemapLoader()
            assert loader.collect_urls([bad_url, good_url]) == [
                "https://x.io/shared",
                "https://x.io/good",
            ]


@pytest.mark.unit
class TestLargeValidSitemap:
    def test_a_large_plain_sitemap_is_read_whole(self):
        count = 20_000
        xml = urlset(*[f"https://large.example.com/page/{i}" for i in range(count)])
        url = "https://large.example.com/sitemap.xml"
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map({url: xml})):
            urls = SitemapLoader().collect_urls([url])

        assert len(urls) == count
        assert urls[0] == "https://large.example.com/page/0"
        assert urls[-1] == f"https://large.example.com/page/{count - 1}"

    def test_a_large_gzipped_sitemap_is_verified_and_read_whole(self):
        count = 5_000
        xml = urlset(*[f"https://gz.example.com/page/{i}" for i in range(count)])
        gz = gzip.compress(xml, compresslevel=6)
        assert _gunzip(gz, "https://gz.example.com/sitemap.xml.gz") == xml

        url = "https://gz.example.com/sitemap.xml.gz"
        with patch("docsgpt.parser.remote.sitemap_loader.fetch_page", serve_map({url: gz})):
            urls = SitemapLoader().collect_urls([url])

        assert len(urls) == count
        assert urls[-1] == f"https://gz.example.com/page/{count - 1}"


@pytest.mark.unit
class TestWebsiteLoaderRecovery:
    def test_a_corrupt_sole_sitemap_falls_back_to_link_crawl(self, web):
        # The truncated sitemap only names /sm/* pages; the real site links
        # every page from its home, so the crawl recovers the full set.
        bad_xml = urlset(*[f"https://x.io/sm/{i}" for i in range(10)])
        bad_gz = gzip.compress(bad_xml)[:-8]
        links = [f"/p{i}" for i in range(6)]
        fake = web({
            "https://x.io/robots.txt": robots("https://x.io/sitemap.xml.gz"),
            "https://x.io/sitemap.xml.gz": ("application/gzip", bad_gz),
            "https://x.io/": page("Home", links=links),
            **{f"https://x.io/p{i}": page(f"P{i}") for i in range(6)},
        })

        loader = WebsiteLoader()
        docs = loader.load_data({"entries": [{"url": "https://x.io/", "mode": "site"}]})

        assert sources(docs) == ["https://x.io/", *[f"https://x.io/p{i}" for i in range(6)]]
        site_report = loader.report["sites"][0]
        assert site_report["found_with"] == "links"
        assert site_report["sitemap_corrupt"] is True
        assert site_report["sitemap_errors"] == ["https://x.io/sitemap.xml.gz"]
        # The corrupt file's prefix URLs were never parsed or fetched.
        assert not any(u.startswith("https://x.io/sm/") for u in fake.fetched)

    def test_a_good_sitemap_beside_a_corrupt_one_is_used(self, web):
        fake = web({
            "https://x.io/robots.txt": robots(
                "https://x.io/bad.xml.gz", "https://x.io/good.xml",
            ),
            "https://x.io/bad.xml.gz": (
                "application/gzip", gzip.compress(urlset(*[f"https://x.io/bad/{i}" for i in range(8)]))[:-8],
            ),
            "https://x.io/good.xml": ("application/xml", urlset("https://x.io/good-a", "https://x.io/good-b")),
            "https://x.io/good-a": page("Good A"),
            "https://x.io/good-b": page("Good B"),
            "https://x.io/": page("Home", links=["/should-not-crawl"]),
            "https://x.io/should-not-crawl": page("Should Not Crawl"),
        })

        loader = WebsiteLoader()
        docs = loader.load_data({"entries": [{"url": "https://x.io/", "mode": "site"}]})

        assert sources(docs) == ["https://x.io/good-a", "https://x.io/good-b"]
        site_report = loader.report["sites"][0]
        assert site_report["found_with"] == "sitemap"
        assert site_report["sitemap_corrupt"] is True
        assert site_report["sitemap_errors"] == ["https://x.io/bad.xml.gz"]
        # The good sitemap produced pages, so no link crawl runs from home.
        assert "https://x.io/" not in fake.fetched
        assert "https://x.io/should-not-crawl" not in fake.fetched

    def test_a_half_xml_sole_sitemap_falls_back_to_link_crawl(self, web):
        full = urlset(*[f"https://x.io/sm/{i}" for i in range(10)])
        half = full[: full.index(b"</urlset>")]
        links = ["/a", "/b"]
        web({
            "https://x.io/robots.txt": robots("https://x.io/sitemap.xml"),
            "https://x.io/sitemap.xml": ("application/xml", half),
            "https://x.io/": page("Home", links=links),
            "https://x.io/a": page("A"),
            "https://x.io/b": page("B"),
        })

        loader = WebsiteLoader()
        docs = loader.load_data({"entries": [{"url": "https://x.io/", "mode": "site"}]})

        assert sorted(sources(docs)) == ["https://x.io/", "https://x.io/a", "https://x.io/b"]
        assert loader.report["sites"][0]["found_with"] == "links"
        assert loader.report["sites"][0]["sitemap_corrupt"] is True
