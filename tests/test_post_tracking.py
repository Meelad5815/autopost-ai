import json
import tempfile
import unittest
from pathlib import Path

from app.services.post_tracking import extract_published_posts


class PublishedPostTrackingTests(unittest.TestCase):
    def test_extracts_only_confirmed_published_posts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = {
                "results": [
                    {"status": "published", "post_id": 431, "title": "Published title", "url": "https://example.com/published"},
                    {"status": "skipped", "post_id": 0, "title": "Skipped title", "url": ""},
                    {"status": "updated", "post_id": 88, "title": "Updated title", "url": "https://example.com/updated"},
                    {"status": "published", "post_id": "bad", "title": "Invalid id", "url": ""},
                    {"status": "published", "post_id": 432, "title": "", "url": ""},
                ]
            }
            path = root / "data/run_reports/run_test.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(report), encoding="utf-8")

            result = extract_published_posts("INFO | Report: data/run_reports/run_test.json", root)
            self.assertEqual(result, [{
                "post_id": 431,
                "title": "Published title",
                "url": "https://example.com/published",
            }])

    def test_missing_report_is_safe_and_returns_no_posts(self):
        self.assertEqual(extract_published_posts("Run completed. No report path."), [])

    def test_malformed_report_is_safe_and_returns_no_posts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "broken.json"
            path.write_text("{broken", encoding="utf-8")
            self.assertEqual(extract_published_posts(f"Report: {path}"), [])


if __name__ == "__main__":
    unittest.main()
