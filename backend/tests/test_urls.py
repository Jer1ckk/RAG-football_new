import unittest

from scrapy import Request
from scrapy.dupefilters import RFPDupeFilter

from sportsfinder.crawler.urls import CrawlRequestFingerprinter, normalize_url


class NormalizeUrlTests(unittest.TestCase):
    def test_removes_tracking_and_fragments_while_preserving_query_fields(self):
        self.assertEqual(
            normalize_url(
                "HTTPS://Sports.Example.Invalid/News/?utm_source=feed&page=2&tag=b&tag=a"
                "&utm_medium=email&filter=a%2Fb&empty=&flag&utm_campaign=week#headlines"
            ),
            "https://sports.example.invalid/News/?page=2&tag=b&tag=a&filter=a%2Fb&empty=&flag",
        )

    def test_only_removes_known_parameter_names(self):
        self.assertEqual(
            normalize_url("https://example.invalid/?utm_custom=1&not_utm_source=2&%75tm_source=3"),
            "https://example.invalid/?utm_custom=1&not_utm_source=2",
        )

    def test_normalizes_only_the_root_slash(self):
        self.assertEqual(normalize_url("https://example.invalid"), "https://example.invalid/")
        self.assertNotEqual(
            normalize_url("https://example.invalid/news"),
            normalize_url("https://example.invalid/news/"),
        )

    def test_rejects_relative_urls_and_credentials(self):
        for url in ("/news", "ftp://example.invalid/news", "https://user@example.invalid/news"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                normalize_url(url)


class DuplicateFilterTests(unittest.TestCase):
    def test_duplicate_filter_uses_normalized_urls_and_preserves_resource_variants(self):
        seen = RFPDupeFilter(fingerprinter=CrawlRequestFingerprinter())
        base = "https://example.invalid/articles"
        self.assertFalse(seen.request_seen(Request(f"{base}?page=1&tag=a&tag=b&utm_source=one")))
        self.assertTrue(seen.request_seen(Request(f"{base}?page=1&tag=a&tag=b&utm_source=two#top")))
        for query in ("page=2&tag=a&tag=b", "page=1&tag=b&tag=a"):
            with self.subTest(query=query):
                self.assertFalse(seen.request_seen(Request(f"{base}?{query}")))
        self.assertFalse(seen.request_seen(Request(f"{base}/?page=1&tag=a&tag=b")))

    def test_duplicate_filter_distinguishes_methods_and_bodies(self):
        seen = RFPDupeFilter(fingerprinter=CrawlRequestFingerprinter())
        url = "https://example.invalid/articles"
        self.assertFalse(seen.request_seen(Request(url)))
        self.assertFalse(seen.request_seen(Request(url, method="POST")))
        self.assertFalse(seen.request_seen(Request(url, method="POST", body=b"data")))
        self.assertTrue(seen.request_seen(Request(url, method="POST", body=b"data")))
