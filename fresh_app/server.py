import json
from pathlib import Path
from urllib.parse import urlparse
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse

app = FastAPI()
CATALOG_PATH = Path(__file__).with_name("catalog.json")


def is_alislam_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "alislam.org" or host.endswith(".alislam.org")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/catalog")
def get_catalog():
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


@app.get("/proxy")
async def proxy(url: str = Query(...)):
    if not is_alislam_url(url):
        raise HTTPException(status_code=403, detail="Only alislam.org is allowed")

    client = httpx.AsyncClient(follow_redirects=True, timeout=30.0)
    req = client.build_request("GET", url)
async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
    req = client.build_request("GET", url)
    resp = await client.send(req, stream=True)
    if resp.status_code >= 400:
        await resp.aclose()
        raise HTTPException(status_code=resp.status_code, detail="Could not load item")

    content_type = resp.headers.get("content-type", "application/octet-stream")

    async def chunks():
        try:
            async for part in resp.aiter_bytes(chunk_size=65536):
                yield part
        finally:
            await resp.aclose()

    return StreamingResponse(
        chunks(),
        media_type=content_type,
        headers={"Content-Disposition": "inline"},
    )



@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>IslamicAI</title>
      <style>
        body { font-family: sans-serif; margin: 0; display: flex; flex-direction: column; height: 100vh; }
        .bar { padding: 10px; border-bottom: 1px solid #ddd; display: flex; gap: 8px; flex-wrap: wrap; }
        #viewer { flex: 1; width: 100%; border: 0; }
      </style>
    </head>
    <body>
      <div class="bar" id="buttons">Loading alislam.org catalog...</div>
      <iframe id="viewer" src="/proxy?url=https://www.alislam.org/library/ebooks"></iframe>

      <script>
        fetch("/catalog").then(r => r.json()).then(data => {
          const box = document.getElementById("buttons");
          box.innerHTML = "";
          for (const item of data.items) {
            const btn = document.createElement("button");
            btn.textContent = item.title;
            btn.onclick = () => {
              document.getElementById("viewer").src = "/proxy?url=" + encodeURIComponent(item.url);
            };
            box.appendChild(btn);
          }
        });
      </script>
    </body>
    </html>
    """
