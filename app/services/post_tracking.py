"""Helpers for recording only posts confirmed by the WordPress run report."""
import json
import re
from pathlib import Path
from typing import Any


_REPORT_LINE = re.compile(r"^.*?Report:\\s*(.+?)\\s*$", re.MULTILINE)


def extract_published_posts(stdout: str, base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Read the JSON run report path printed by autopost and return confirmed posts."""
    match = _REPORT_LINE.search(stdout or "")
    if not match:
        return []

    report_path = Path(match.group(1).strip())
    if not report_path.is_absolute():
        report_path = (base_dir or Path.cwd()) / report_path

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    results = report.get("results", []) if isinstance(report, dict) else []
    if not isinstance(results, list):
        return []

    published: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict) or item.get("status") != "published":
            continue
        try:
            post_id = int(item.get("post_id", 0))
        except (TypeError, ValueError):
            continue
        title = str(item.get("title", "")).strip()
        url = str(item.get("url", "")).strip()
        if post_id <= 0 or not title:
            continue
        published.append({"post_id": post_id, "title": title, "url": url})
    return published
