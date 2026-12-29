import re
import time
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

import requests
from requests.auth import HTTPBasicAuth


def request(method: str, base_url: str, path: str, user: str, app_password: str, timeout: int, **kwargs: Any) -> requests.Response:
    url = f"{base_url.rstrip('/')}/wp-json/wp/v2/{path.lstrip('/')}"
    return requests.request(method, url, auth=HTTPBasicAuth(user, app_password), timeout=timeout, **kwargs)


def get_posts(base_url: str, user: str, app_password: str, timeout: int, per_page: int = 100) -> List[Dict[str, Any]]:
    # Keep WordPress queries lightweight; some shared hosts return 504 for large pages.
    safe_per_page = min(50, max(1, int(per_page)))
    params = {"per_page": safe_per_page, "_fields": "id,date,link,slug,title,content"}
    retryable_statuses = {429, 500, 502, 503, 504}
    last_error: Optional[Exception] = None

    for attempt in range(1, 5):
        try:
            resp = request(
                "GET",
                base_url,
                "posts",
                user,
                app_password,
                timeout,
                params=params,
            )
            if resp.status_code not in retryable_statuses:
                resp.raise_for_status()
                return resp.json()

            last_error = requests.HTTPError(
                f"WordPress posts endpoint returned HTTP {resp.status_code}",
                response=resp,
            )
            retry_after = resp.headers.get("Retry-After")
            try:
                delay = min(30, max(1, int(retry_after))) if retry_after else min(2 ** attempt, 8)
            except (TypeError, ValueError):
                delay = min(2 ** attempt, 8)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code not in retryable_statuses:
                raise
            last_error = exc
            delay = min(2 ** attempt, 8)
        except requests.RequestException as exc:
            last_error = exc
            delay = min(2 ** attempt, 8)

        if attempt < 4:
            time.sleep(delay)

    raise RuntimeError(
        f"Unable to fetch WordPress posts after 4 attempts: {last_error}"
    ) from last_error


def ensure_term(base_url: str, user: str, app_password: str, timeout: int, taxonomy: str, name: str, slug: str) -> int:
    get_resp = request(
        "GET",
        base_url,
        taxonomy,
        user,
        app_password,
        timeout,
        params={"slug": slug, "per_page": 1},
    )
    get_resp.raise_for_status()
    found = get_resp.json()
    if found:
        return int(found[0]["id"])

    create_resp = request(
        "POST", base_url, taxonomy, user, app_password, timeout, json={"name": name, "slug": slug}
    )
    if create_resp.status_code not in (200, 201):
        raise RuntimeError(f"taxonomy create failed: {create_resp.status_code} {create_resp.text[:300]}")
    return int(create_resp.json()["id"])


def near_duplicate(title: str, existing_titles: List[str], threshold: float = 0.95) -> bool:
    for existing in existing_titles:
        if SequenceMatcher(a=title.lower().strip(), b=existing.lower().strip()).ratio() >= threshold:
            return True
    return False


def publish_with_retry(
    payload: Dict[str, Any],
    base_url: str,
    user: str,
    app_password: str,
    timeout: int,
    retries: int,
) -> Dict[str, Any]:
    for attempt in range(1, retries + 1):
        try:
            resp = request("POST", base_url, "posts", user, app_password, timeout, json=payload)
            if resp.status_code in (200, 201):
                return resp.json()
        except requests.RequestException:
            pass
        if attempt < retries:
            time.sleep(2 ** attempt)
    raise RuntimeError("WordPress publish failed after retries")


def update_post(
    post_id: int,
    payload: Dict[str, Any],
    base_url: str,
    user: str,
    app_password: str,
    timeout: int,
) -> Dict[str, Any]:
    resp = request("POST", base_url, f"posts/{post_id}", user, app_password, timeout, json=payload)
    resp.raise_for_status()
    return resp.json()


def schedule_iso(index: int, mode: str, interval_minutes: int) -> Optional[str]:
    if mode != "future":
        return None
    return (datetime.now(timezone.utc) + timedelta(minutes=index * interval_minutes)).isoformat()


def clean_title(rendered: str) -> str:
    return re.sub(r"<[^>]+>", "", rendered).strip()
