import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote, unquote, urljoin, urlparse

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel
import httpx

app = FastAPI(title="IslamicAI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "pdfs"
CATALOG_PATH = BASE_DIR / "catalog.json"
INDEX_PATH = BASE_DIR / "alislam_index.json"
INDEX_HTML_PATH = BASE_DIR / "index.html"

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


def _find_pdf_file(filename: str) -> Optional[Path]:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".pdf"):
        return None

    candidates = [
        BASE_DIR / safe_name,
        PDF_DIR / safe_name,
        BASE_DIR.parent / safe_name,
        BASE_DIR.parent / "pdfs" / safe_name,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _pdf_response(pdf_path: Path, download_name: str) -> FileResponse:
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=download_name,
        headers={
            "Content-Disposition": f'inline; filename="{download_name}"',
            "Cache-Control": "public, max-age=3600",
        },
    )


def _load_entries() -> List[Dict[str, Any]]:
    for path in (INDEX_PATH, CATALOG_PATH):
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
                if isinstance(data, dict) and isinstance(data.get("items"), list):
                    return data["items"]
            except Exception:
                pass
    return []


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> Dict[str, Any]:
    quran_file = _find_pdf_file("Holy-Quran-Arabic.pdf")
    return {
        "status": "ok",
        "base_dir": str(BASE_DIR),
        "quran_pdf_found": quran_file is not None,
        "quran_pdf_path": str(quran_file) if quran_file else None,
        "gemini_configured": bool(GEMINI_API_KEY),
        "gemini_model": GEMINI_MODEL,
        "entries_count": len(_load_entries()),
    }


@app.get("/Holy-Quran-Arabic.pdf")
def serve_quran_pdf() -> FileResponse:
    pdf_path = _find_pdf_file("Holy-Quran-Arabic.pdf")
    if not pdf_path:
        raise HTTPException(status_code=404, detail="Holy-Quran-Arabic.pdf not found")
    return _pdf_response(pdf_path, "Holy-Quran-Arabic.pdf")

@app.get("/Life-of-Muhammad.pdf")
def get_life_of_muhammad_pdf():
    pdf_file = _find_pdf_file("Life-of-Muhammad.pdf")
    if not pdf_file:
        raise HTTPException(status_code=404, detail="Life-of-Muhammad.pdf not found")
    return FileResponse(
        path=pdf_file,
        media_type="application/pdf",
        headers={"Content-Disposition": 'inline; filename="Life-of-Muhammad.pdf"'},
    )

@app.get("/catalog")
def get_catalog() -> JSONResponse:
    entries = _load_entries()
    return JSONResponse({"count": len(entries), "items": entries})


@app.get("/search")
def search_entries(
    q: str = Query("", min_length=0),
    section: Optional[str] = None,
) -> Dict[str, Any]:
    query = q.strip().lower()
    entries = _load_entries()
    matches: List[Dict[str, Any]] = []

    for item in entries:
        item_section = str(item.get("section") or item.get("category") or "").lower()
        if section and section.lower() != "all" and item_section != section.lower():
            continue
        haystack = json.dumps(item, ensure_ascii=False).lower()
        if not query or query in haystack:
            matches.append(item)

    return {"query": q, "count": len(matches), "results": matches[:100]}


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


from typing import Any, Dict, List, Optional
import httpx
from pydantic import BaseModel


class HistoryTurn(BaseModel):
    role: str  # "user" or "model"
    text: str


class ActiveState(BaseModel):
    query: str = ""
    section: str = ""
    title: str = ""
    pdf_file: str = ""
    pdf_page: Optional[int] = None
    recent_titles: List[str] = []


class AskRequest(BaseModel):
    title: str = ""
    section: str = ""
    url: str = ""
    context: str = ""
    question: str = ""
    history: List[HistoryTurn] = []
    active_state: Optional[ActiveState] = None
    page_image_data_url: Optional[str] = None


@app.post("/ask")
async def ask_ai(payload: AskRequest) -> Dict[str, Any]:
    system_instruction = (
        "You are IslamicAI, a helpful reading assistant for Holy-Quran-Arabic.pdf "
        "and Life-of-Muhammad.pdf. Use the user's active reading/search state and "
        "conversation history first. Never ask for a URL or link when a title, "
        "section, PDF filename, PDF page, or recent history is present. If exact "
        "verse or page text was not provided, clearly note that while still "
        "answering in context."
    )

    active = payload.active_state
    state_lines: List[str] = []
    if active:
        if active.title:
            state_lines.append(f"Active book/entry: {active.title}")
        if active.pdf_file:
            state_lines.append(f"Active PDF: {active.pdf_file}")
        if active.pdf_page:
            state_lines.append(f"Active page: {active.pdf_page}")
        if active.section:
            state_lines.append(f"Section: {active.section}")
        if active.query:
            state_lines.append(f"Last search: {active.query}")
        if active.recent_titles:
            state_lines.append("Recently viewed: " + ", ".join(active.recent_titles[:6]))

    if not state_lines:
        if payload.title:
            state_lines.append(f"Title: {payload.title}")
        if payload.section:
            state_lines.append(f"Section: {payload.section}")
        if payload.url:
            state_lines.append(f"URL: {payload.url}")
        if payload.context:
            state_lines.append(f"Context: {payload.context[:1500]}")

    question_text = payload.question or "Explain this entry clearly."
    current_user_text = "\n".join(state_lines + [f"Question: {question_text}"])

    contents: List[Dict[str, Any]] = []
    for turn in payload.history[-10:]:
        role = "model" if turn.role in ("model", "assistant") else "user"
        if turn.text.strip():
            contents.append({"role": role, "parts": [{"text": turn.text}]})

    contents.append({"role": "user", "parts": [{"text": current_user_text}]})

    body: Dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
    }

    title_check = ((active.title if active else "") or payload.title or "").lower()
    pdf_name = (
        "Life-of-Muhammad.pdf"
        if "muhammad" in title_check
        else "Holy-Quran-Arabic.pdf"
    )

    if not GEMINI_API_KEY:
        return {
            "answer": (
                f"Reference: {payload.title or 'Holy Quran (Arabic)'} "
                f"(file: {pdf_name}). Set GEMINI_API_KEY in Render "
                "environment variables to enable live AI answers."
            )
        }

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(endpoint, json=body)
        resp.raise_for_status()
        data = resp.json()

    candidates = data.get("candidates") or []
    parts = (
        candidates[0].get("content", {}).get("parts", [])
        if candidates
        else []
    )
    answer = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
    return {"answer": answer or "No response received."}

    answer = "".join(p.get("text", "") for p in parts).strip()
    return {"answer": answer or "No response text returned."}
