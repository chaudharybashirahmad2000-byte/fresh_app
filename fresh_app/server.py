import json
import os
import re
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlparse

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel
import httpx

app = FastAPI(title="IslamicAI")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CATALOG_PATH = Path(__file__).parent / "catalog.json"

SYSTEM_PROMPT = (
    "You are IslamicAI, a helpful assistant for exploring alislam.org books, "
    "articles, and videos. Answer clearly and accurately. When a page URL is "
    "provided, focus on that topic and state clearly if you cannot directly "
    "inspect private or unrendered page text."
)


def normalize_alislam_url(raw_url: str) -> str:
    url = (raw_url or "").strip()
    for _ in range(2):
        decoded = unquote(url)
        if decoded == url:
            break
        url = decoded

    url = re.sub(r"(/search/?)X3F(q=)", r"\1?\2", url)
    url = re.sub(r"([?&])X3F(q=)", r"\1\2", url)

    if url.startswith("/"):
        url = urljoin("https://www.alislam.org", url)

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or not (
        host == "alislam.org" or host.endswith(".alislam.org")
    ):
        raise HTTPException(status_code=400, detail="Invalid Al Islam URL")

    return url


def is_alislam_url(url: str) -> bool:
    try:
        normalize_alislam_url(url)
        return True
    except HTTPException:
        return False


def rewrite_html_paths(html: str, base_url: str) -> str:
    def _replace_attr(match: re.Match) -> str:
        attr, quote_char, target = match.group(1), match.group(2), match.group(3)
        if target.startswith(("/library/", "/_next/", "library/", "_next/")):
            absolute = urljoin(base_url, target)
            return f"{attr}={quote_char}/proxy?url={quote(absolute, safe='')}{quote_char}"
        return match.group(0)

    return re.sub(r'\b(href|src)=([\'"])(.*?)\2', _replace_attr, html, flags=re.IGNORECASE)


@app.get("/proxy")
async def proxy(url: str = Query(...)):
    target_url = normalize_alislam_url(url)

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=20.0) as client:
            resp = await client.get(
                target_url,
                headers={"User-Agent": "Mozilla/5.0 (IslamicAI Proxy)"},
            )
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Could not load item")

    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail="Could not load item")

    content_type = resp.headers.get("content-type", "text/html; charset=utf-8")
    if "text/html" in content_type.lower():
        body = rewrite_html_paths(resp.text, str(resp.url))
        return Response(content=body, media_type=content_type)

    return Response(content=resp.content, media_type=content_type)


@app.get("/library/{asset_path:path}")
async def proxy_library_asset(asset_path: str, request: Request):
    query = f"?{request.url.query}" if request.url.query else ""
    target_url = normalize_alislam_url(f"https://www.alislam.org/library/{asset_path}{query}")

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=20.0) as client:
            resp = await client.get(
                target_url,
                headers={"User-Agent": "Mozilla/5.0 (IslamicAI Proxy)"},
            )
    except httpx.HTTPError:
        raise HTTPException(status_code=404, detail="Asset not found")

    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail="Asset not found")

    content_type = resp.headers.get("content-type", "application/octet-stream")
    return Response(content=resp.content, media_type=content_type)
