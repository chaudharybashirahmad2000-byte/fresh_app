import json
from pathlib import Path
from fastapi import Query

INDEX_PATH = Path(__file__).parent / "alislam_index.json"
ALISLAM_INDEX = json.loads(INDEX_PATH.read_text(encoding="utf-8"))

@app.get("/search")
def search_alislam(q: str = Query("", min_length=1), limit: int = 10):
    terms = [t for t in q.lower().split() if t]
    scored = []

    for item in ALISLAM_INDEX:
        title = str(item.get("title", "")).lower()
        section = str(item.get("section", "")).lower()
        snippet = str(item.get("snippet", "")).lower()
        haystack = f"{title} {section} {snippet}"

        score = 0
        for term in terms:
            if term in title:
                score += 5
            if term in section:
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
