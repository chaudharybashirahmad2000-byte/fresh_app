import json
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "alislam_index.json"


def load_alislam_index() -> list[dict[str, Any]]:
    if not INDEX_PATH.exists():
        return []
    raw = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("entries", "items", "records", "results", "data"):
            if isinstance(raw.get(key), list):
                return raw[key]
    return []


ALISLAM_INDEX: list[dict[str, Any]] = load_alislam_index()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

app = FastAPI(title="IslamicAI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    prompt: str
    context: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "has_key": bool(GEMINI_API_KEY),
        "model": GEMINI_MODEL,
        "indexed_entries": len(ALISLAM_INDEX),
    }


@app.get("/search")
def search_alislam(
    q: str = Query("", min_length=1),
    category: str | None = None,
    limit: int = Query(15, ge=1, le=50),
) -> dict[str, Any]:
    terms = [t.lower() for t in q.strip().split() if t.strip()]
    cat_filter = category.strip().lower() if category else None

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in ALISLAM_INDEX:
        item_cat = str(
            item.get("category") or item.get("type") or item.get("section") or ""
        ).lower()
        if cat_filter and cat_filter not in item_cat:
            continue

        title = str(item.get("title", "")).lower()
        section = str(item.get("section", "")).lower()
        author = str(item.get("author", "")).lower()
        snippet = str(
            item.get("snippet") or item.get("description") or item.get("summary") or ""
        ).lower()

        score = 0
        for term in terms:
            if term in title:
                score += 6
            if term in section or term in item_cat:
                score += 3
            if term in author:
                score += 2
            if term in snippet:
                score += 1

        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = [item for _, item in scored[:limit]]

    return {
        "query": q,
        "total_indexed": len(ALISLAM_INDEX),
        "count": len(results),
        "results": results,
    }


@app.post("/ask")
def ask_ai(payload: AskRequest) -> dict[str, Any]:
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured.")

    question = payload.prompt.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    local_hits = search_alislam(q=question, limit=4)["results"]
    sources_text = "\n".join(
        f"- {r.get('title', 'Untitled')} ({r.get('url', '')}): {r.get('snippet', '')}"
        for r in local_hits
    )

    system_instruction = (
        "You are IslamicAI, a helpful assistant grounded in alislam.org materials. "
        "Be accurate, concise, and cite provided sources when relevant."
    )
    combined_prompt = (
        f"{system_instruction}\n\n"
        f"Local Index Context:\n{sources_text or 'None'}\n\n"
        f"User Question:\n{question}"
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    body = json.dumps({"contents": [{"parts": [{"text": combined_prompt}]}]}).encode(
        "utf-8"
    )

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise HTTPException(status_code=exc.code, detail=detail) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    candidates = data.get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
    answer = "".join(p.get("text", "") for p in parts).strip()

    return {
        "model": GEMINI_MODEL,
        "answer": answer,
        "sources": local_hits,
    }


@app.get("/")
def serve_index():
    for candidate in ("index.html", "static/index.html"):
        file_path = BASE_DIR / candidate
        if file_path.exists():
            return FileResponse(file_path)
    return {"app": "IslamicAI", "status": "running", "indexed_entries": len(ALISLAM_INDEX)}
