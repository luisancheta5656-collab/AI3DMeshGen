"""
DuckDuckGo image search via the ddgs library — no API key required.
Thumbnails are downloaded eagerly by the backend and returned as base64
so the WPF client never has to deal with CDN header restrictions.
"""

import base64
import logging
import time
from typing import List

import requests

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_DELAY = 2.0   # seconds; multiplied by attempt number for exponential back-off

# A persistent session with browser-like headers prevents most CDN 403s when
# fetching thumbnails from DuckDuckGo's image proxy.
_THUMB_SESSION = requests.Session()
_THUMB_SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept":   "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Referer":  "https://duckduckgo.com/",
})


def _fetch_thumbnail_b64(url: str) -> tuple[str, str]:
    """Download a thumbnail and return (base64_data, mime_type), or ("", "") on error."""
    if not url:
        return "", ""
    try:
        resp = _THUMB_SESSION.get(url, timeout=8, allow_redirects=True)
        resp.raise_for_status()
        mime = resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
        b64  = base64.b64encode(resp.content).decode("ascii")
        return b64, mime
    except Exception as exc:
        logger.debug("Thumbnail fetch failed for %s: %s", url, exc)
        return "", ""


def search_images(query: str, count: int = 6) -> List[dict]:
    try:
        from ddgs import DDGS
    except ImportError:
        raise RuntimeError("ddgs not installed. Run: pip install ddgs")

    logger.info("DuckDuckGo image search: %r (count=%d)", query, count)

    # A short sleep before the first request reduces the chance of a
    # rate-limit response from DuckDuckGo's API.
    time.sleep(1.0)

    # Retry with exponential back-off; DDG occasionally returns 202/429 on
    # the first attempt.
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            with DDGS() as ddgs:
                raw = list(ddgs.images(query, max_results=count, safesearch="off"))
            break
        except Exception as exc:
            if attempt < _MAX_RETRIES:
                logger.warning("DuckDuckGo attempt %d failed (%s) — retrying in %.1fs…",
                               attempt, exc, _RETRY_DELAY * attempt)
                time.sleep(_RETRY_DELAY * attempt)
            else:
                raise RuntimeError(
                    f"DuckDuckGo image search failed after {_MAX_RETRIES} attempts: {exc}"
                ) from exc

    results = []
    for item in raw[:count]:
        thumb_url = item.get("thumbnail", "")
        b64, mime = _fetch_thumbnail_b64(thumb_url)
        results.append({
            "thumbnail_url":  thumb_url,
            "thumbnail_b64":  b64,
            "thumbnail_mime": mime,
            "content_url":    item.get("image", ""),   # full-resolution URL
            "title":          item.get("title", ""),
            "width":          item.get("width", 0),
            "height":         item.get("height", 0),
        })

    logger.info("DuckDuckGo returned %d results (%d with thumbnails).",
                len(results), sum(1 for r in results if r["thumbnail_b64"]))
    return results
