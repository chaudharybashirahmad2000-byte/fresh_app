import json
import os
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
import httpx

app = FastAPI(title="IslamicAI")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CATALOG_PATH = Path(__file__).parent / "catalog.json"

SYSTEM_PROMPT = (
    "You are IslamicAI, a helpful assistant for exploring alislam.org books, "
    "articles, and videos. Answer clearly and accurately. When a page URL is "
    "provided, focus on that topic and state clearly if you cannot directly "
    "inspect private or unrendered page text."
)


def is_alislam_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        return parsed.scheme in ("http", "https") and (
            host == "alislam.org" or host.endswith(".alislam.org")
        )
    except Exception:
        return False


class ChatRequest(BaseModel):
    message: str
    current_url: str = ""
    history: list[dict] = []


@app.get("/health")
def health():
    return {"status": "ok", "has_key": bool(GEMINI_API_KEY), "model": GEMINI_MODEL}


@app.get("/catalog")
def get_catalog():
    if CATALOG_PATH.exists():
        try:
            return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "items": [
            {"title": "Al Islam Home", "url": "https://www.alislam.org/"},
            {"title": "Books / Library", "url": "https://www.alislam.org/library/ebooks"},
            {"title": "Articles", "url": "https://www.alislam.org/articles/"},
            {"title": "Videos", "url": "https://www.alislam.org/videos/"},
        ]
    }


@app.get("/proxy")
async def proxy(url: str = Query(...)):
    if not is_alislam_url(url):
        raise HTTPException(status_code=403, detail="Only alislam.org is allowed")

    client = httpx.AsyncClient(follow_redirects=True, timeout=30.0)
    req = client.build_request("GET", url)
    resp = await client.send(req, stream=True)
    if resp.status_code >= 400:
        await resp.aclose()
        await client.aclose()
        raise HTTPException(status_code=resp.status_code, detail="Could not load item")

    content_type = resp.headers.get("content-type", "application/octet-stream")

    async def chunks():
        try:
            async for part in resp.aiter_bytes(chunk_size=65536):
                yield part
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(
        chunks(),
        media_type=content_type,
        headers={"Content-Disposition": "inline"},
    )


@app.post("/chat")
async def chat(req: ChatRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not set in Render Environment variables.",
        )

    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    context_note = f"\n\n[Currently viewing: {req.current_url}]" if req.current_url else ""

    contents = []
    for turn in req.history[-10:]:
        role = turn.get("role", "user")
        msg_text = str(turn.get("text", "")).strip()
        if msg_text and role in ("user", "model"):
            contents.append({"role": role, "parts": [{"text": msg_text}]})

    contents.append({"role": "user", "parts": [{"text": text + context_note}]})

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(url, json=payload)

    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=resp.text[:500])

    data = resp.json()
    try:
        reply = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        reply = "No response text was returned by the model."

    return {"reply": reply}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>IslamicAI</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, sans-serif;
      display: flex; flex-direction: column; height: 100vh;
      background: #0f1115; color: #f1f5f9;
    }
    .topbar {
      display: flex; flex-wrap: wrap; gap: 8px; padding: 10px 12px;
      background: #161922; border-bottom: 1px solid #262b38; align-items: center;
    }
    .brand { font-weight: 700; color: #38bdf8; font-size: 16px; }
    .nav-btns { display: flex; gap: 6px; flex-wrap: wrap; }
    .nav-btns button {
      background: #232836; color: #e2e8f0; border: 1px solid #333a4d;
      border-radius: 6px; padding: 6px 10px; cursor: pointer; font-size: 13px;
    }
    .search-group { display: flex; gap: 6px; flex: 1; min-width: 240px; }
    .search-group input {
      flex: 1; padding: 7px 10px; border-radius: 8px;
      border: 1px solid #333a4d; background: #0f1115; color: #fff; font-size: 14px;
    }
    .search-group button {
      padding: 7px 12px; border-radius: 8px; border: 0; cursor: pointer;
      font-weight: 600; font-size: 13px; color: #fff;
    }
    .btn-site { background: #0284c7; }
    .btn-ai-top { background: #16a34a; }
    #viewer { flex: 1; width: 100%; border: 0; background: #fff; }
    #drawer {
      display: none; flex-direction: column; max-height: 44vh; min-height: 180px;
      background: #13161f; border-top: 1px solid #2d3446;
    }
    #drawer.open { display: flex; }
    .drawer-head {
      display: flex; justify-content: space-between; align-items: center;
      padding: 6px 12px; background: #1b202d; font-size: 13px; color: #94a3b8;
    }
    .drawer-head button {
      background: transparent; border: 0; color: #e2e8f0; cursor: pointer; font-size: 15px;
    }
    #chatLog {
      flex: 1; overflow-y: auto; padding: 10px 12px;
      display: flex; flex-direction: column; gap: 10px;
    }
    .msg {
      padding: 10px 12px; border-radius: 12px; max-width: 88%;
      white-space: pre-wrap; line-height: 1.45; font-size: 14px;
    }
    .msg.user { background: #2563eb; align-self: flex-end; color: #fff; }
    .msg.bot { background: #1f2433; border: 1px solid #2e364a; align-self: flex-start; color: #e2e8f0; }
    .bottom-ai {
      display: flex; gap: 8px; padding: 10px 12px;
      background: #161922; border-top: 1px solid #262b38; align-items: center;
    }
    .bottom-ai input {
      flex: 1; padding: 11px 14px; border-radius: 22px;
      border: 1px solid #333a4d; background: #0f1115; color: #fff; font-size: 15px;
    }
    .bottom-ai button {
      padding: 11px 18px; border-radius: 22px; border: 0;
      background: #16a34a; color: #fff; font-weight: 600; cursor: pointer; font-size: 14px;
    }
  </style>
</head>
<body>
  <div class="topbar">
    <span class="brand">IslamicAI</span>
    <div class="nav-btns" id="navBtns"></div>
    <div class="search-group">
      <input id="topSearch" placeholder="Search Al Islam or ask AI..." />
      <button class="btn-site" type="button" onclick="searchSite()">Search Al Islam</button>
      <button class="btn-ai-top" type="button" onclick="askFromTop()">Ask AI</button>
    </div>
  </div>
  <iframe id="viewer" src="/proxy?url=https://www.alislam.org/library/ebooks"></iframe>
  <div id="drawer">
    <div class="drawer-head">
      <span id="ctxLabel">IslamicAI Chat</span>
      <button type="button" onclick="toggleDrawer(false)">✕ Close</button>
    </div>
    <div id="chatLog"></div>
  </div>
  <form class="bottom-ai" id="aiForm">
    <input id="aiInput" placeholder="Ask IslamicAI about this book, article, video, or anything in Al Islam..." autocomplete="off" />
    <button type="submit">Send</button>
  </form>
  <script>
    const viewer = document.getElementById("viewer");
    const navBtns = document.getElementById("navBtns");
    const drawer = document.getElementById("drawer");
    const chatLog = document.getElementById("chatLog");
    const aiInput = document.getElementById("aiInput");
    const topSearch = document.getElementById("topSearch");
    const ctxLabel = document.getElementById("ctxLabel");
    let currentUrl = "https://www.alislam.org/library/ebooks";
    const history = [];

    function openPage(url) {
      currentUrl = url;
      viewer.src = "/proxy?url=" + encodeURIComponent(url);
      ctxLabel.textContent = "Chatting about: " + url;
    }
    function searchSite() {
      const q = topSearch.value.trim();
      if (q) openPage("https://www.alislam.org/search/?q=" + encodeURIComponent(q));
    }
    function askFromTop() {
      const q = topSearch.value.trim();
      if (!q) return;
      topSearch.value = "";
      sendMessage(q);
    }
    function toggleDrawer(show) {
      drawer.classList.toggle("open", show);
    }
    function addMsg(text, cls) {
      const div = document.createElement("div");
      div.className = "msg " + cls;
      div.textContent = text;
      chatLog.appendChild(div);
      chatLog.scrollTop = chatLog.scrollHeight;
      return div;
    }
    async function sendMessage(text) {
      if (!text) return;
      toggleDrawer(true);
      addMsg(text, "user");
      const bot = addMsg("Thinking...", "bot");
      try {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text, current_url: currentUrl, history })
        });
        const data = await res.json();
        if (res.ok) {
          bot.textContent = data.reply;
          history.push({ role: "user", text });
          history.push({ role: "model", text: data.reply });
        } else {
          bot.textContent = data.detail || "Error calling AI.";
        }
      } catch (err) {
        bot.textContent = "Network error: " + err.message;
      }
    }
    document.getElementById("aiForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const text = aiInput.value.trim();
      aiInput.value = "";
      sendMessage(text);
    });
    fetch("/catalog").then(r => r.json()).then(data => {
      (data.items || []).forEach(item => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = item.title;
        btn.onclick = () => openPage(item.url);
        navBtns.appendChild(btn);
      });
    }).catch(() => {});
  </script>
</body>
</html>"""
