import os
from collections import deque
from typing import Deque, Dict, List, Optional
from fastapi import FastAPI, Header, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from cache_engine import SpecCacheEngine
from router import SpecRouter

app = FastAPI(title="SpecCache AI Gateway", version="1.0.0")
cache = SpecCacheEngine(db_path="speccache.db", similarity_threshold=0.72)
router = SpecRouter()

stats = {
    "total_requests": 0,
    "exact_hits": 0,
    "semantic_hits": 0,
    "misses": 0,
    "bypasses": 0,
    "tokens_saved": 0,
    "cost_saved_usd": 0.0,
    "baseline_latency_ms": 0.0,
    "actual_latency_ms": 0.0,
}
recent_logs: Deque[Dict] = deque(maxlen=25)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = "auto"
    messages: List[ChatMessage]
    similarity_threshold: Optional[float] = None


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    response: Response,
    x_cache_control: Optional[str] = Header(default=""),
):
    user_messages = [m.content for m in req.messages if m.role == "user"]
    prompt = user_messages[-1] if user_messages else req.messages[-1].content
    force_bypass = "no-cache" in x_cache_control.lower()

    decision = router.analyze(prompt, force_bypass=force_bypass)
    stats["total_requests"] += 1

    if not decision.cacheable:
        stats["bypasses"] += 1
        text, tokens, cost, latency_ms = await router.generate(prompt, decision.selected_model)
        stats["baseline_latency_ms"] += latency_ms
        stats["actual_latency_ms"] += latency_ms

        response.headers["X-SpecCache-Status"] = "BYPASS"
        response.headers["X-SpecCache-Model"] = decision.selected_model
        response.headers["X-SpecCache-Latency-Ms"] = str(latency_ms)

        recent_logs.appendleft({
            "prompt": prompt[:75],
            "status": "BYPASS",
            "similarity": 0.0,
            "model": decision.selected_model,
            "latency_ms": latency_ms,
            "saved_usd": 0.0,
        })
        return _format_openai_response(text, decision.selected_model, tokens, "BYPASS", 0.0, latency_ms)

    hit = cache.lookup(prompt, threshold=req.similarity_threshold)
    if hit.status in ("EXACT_HIT", "SEMANTIC_HIT"):
        if hit.status == "EXACT_HIT":
            stats["exact_hits"] += 1
        else:
            stats["semantic_hits"] += 1

        est_upstream_ms = 320.0 if "pro" in (hit.model_used or "") else 240.0
        stats["tokens_saved"] += hit.tokens_saved
        stats["cost_saved_usd"] = round(stats["cost_saved_usd"] + hit.cost_saved_usd, 6)
        stats["baseline_latency_ms"] += est_upstream_ms
        stats["actual_latency_ms"] += hit.lookup_ms

        response.headers["X-SpecCache-Status"] = hit.status
        response.headers["X-SpecCache-Similarity"] = str(hit.similarity)
        response.headers["X-SpecCache-Model"] = hit.model_used or "cached"
        response.headers["X-SpecCache-Latency-Ms"] = str(hit.lookup_ms)

        recent_logs.appendleft({
            "prompt": prompt[:75],
            "status": hit.status,
            "similarity": hit.similarity,
            "model": hit.model_used,
            "latency_ms": hit.lookup_ms,
            "saved_usd": hit.cost_saved_usd,
        })
        return _format_openai_response(
            hit.response or "", hit.model_used or "cached", hit.tokens_saved, hit.status, hit.similarity, hit.lookup_ms
        )

    stats["misses"] += 1
    text, tokens, cost, latency_ms = await router.generate(prompt, decision.selected_model)
    cache.store(prompt, text, decision.selected_model, tokens, cost)

    stats["baseline_latency_ms"] += latency_ms
    stats["actual_latency_ms"] += latency_ms

    response.headers["X-SpecCache-Status"] = "MISS"
    response.headers["X-SpecCache-Similarity"] = "0.0"
    response.headers["X-SpecCache-Model"] = decision.selected_model
    response.headers["X-SpecCache-Latency-Ms"] = str(latency_ms)

    recent_logs.appendleft({
        "prompt": prompt[:75],
        "status": "MISS",
        "similarity": 0.0,
        "model": decision.selected_model,
        "latency_ms": latency_ms,
        "saved_usd": 0.0,
    })
    return _format_openai_response(text, decision.selected_model, tokens, "MISS", 0.0, latency_ms)


def _format_openai_response(
    content: str, model: str, tokens: int, cache_status: str, similarity: float, latency_ms: float
) -> Dict:
    return {
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"total_tokens": tokens},
        "speccache": {
            "status": cache_status,
            "similarity": similarity,
            "latency_ms": latency_ms,
            "embedder_backend": cache.embedder.backend,
            "live_llm_connected": bool(router.api_key),
        },
    }


@app.get("/api/telemetry")
def get_telemetry():
    total = stats["total_requests"]
    hits = stats["exact_hits"] + stats["semantic_hits"]
    hit_rate = round((hits / total) * 100.0, 1) if total > 0 else 0.0
    speedup = (
        round(stats["baseline_latency_ms"] / stats["actual_latency_ms"], 2)
        if stats["actual_latency_ms"] > 0
        else 1.0
    )
    return {
        **stats,
        "hit_rate_pct": hit_rate,
        "speedup_x": speedup,
        "cost_saved_inr": round(stats["cost_saved_usd"] * 84.5, 4),
        "cached_entries": len(cache._ids),
        "embedder_backend": cache.embedder.backend,
        "live_llm_connected": bool(router.api_key),
        "recent_logs": list(recent_logs),
    }


@app.post("/api/cache/clear")
def clear_cache():
    cache.clear()
    for k in stats:
        stats[k] = 0.0 if isinstance(stats[k], float) else 0
    recent_logs.clear()
    return {"cleared": True}


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SpecCache | Semantic LLM Proxy & Router</title>
<style>
  :root { --bg:#0b0f17; --card:#131a26; --border:#232f42; --text:#e6edf7; --muted:#8b9bb4; --accent:#38bdf8; }
  * { box-sizing:border-box; font-family:Inter, system-ui, -apple-system, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); padding:24px; }
  .wrap { max-width:1100px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:24px; }
  h1 { margin:0; font-size:22px; letter-spacing:-0.4px; }
  .badge { background:#172554; color:var(--accent); border:1px solid #1e3a8a; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; }
  .grid { display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; margin-bottom:24px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:0.6px; }
  .val { font-size:26px; font-weight:700; margin-top:6px; }
  .sub { color:var(--muted); font-size:12px; margin-top:4px; }
  .box { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:24px; }
  .row { display:flex; gap:10px; }
  input { flex:1; background:#0b0f17; border:1px solid var(--border); color:var(--text); padding:11px 14px; border-radius:8px; font-size:14px; }
  button { background:var(--accent); color:#04101d; border:none; padding:11px 18px; border-radius:8px; font-weight:600; cursor:pointer; }
  button.sec { background:#1e293b; color:var(--text); }
  .presets { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
  .chip { background:#1e293b; color:#cbd5e1; border:1px solid var(--border); padding:6px 10px; border-radius:6px; font-size:12px; cursor:pointer; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:10px 8px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:600; }
  .tag { padding:3px 8px; border-radius:6px; font-weight:600; font-size:11px; }
  .EXACT_HIT { background:#14532d; color:#86efac; }
  .SEMANTIC_HIT { background:#0c4a6e; color:#7dd3fc; }
  .MISS { background:#78350f; color:#fcd34d; }
  .BYPASS { background:#450a0a; color:#fca5a5; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>SpecCache <span style="color:var(--muted);font-weight:400;">| Semantic LLM Proxy &amp; Complexity Router</span></h1>
      <div class="sub">Built by Genius Nishchal &bull; Two-Tier SHA-256 + 384-d Cosine Similarity Engine</div>
    </div>
    <span class="badge" id="backendBadge">Ready</span>
  </header>

  <div class="grid">
    <div class="card"><div class="label">Cache Hit Rate</div><div class="val" id="hitRate">0%</div><div class="sub" id="hitSplit">0 Exact / 0 Semantic</div></div>
    <div class="card"><div class="label">Effective Speedup</div><div class="val" id="speedup">1.0x</div><div class="sub" id="latComp">0 ms actual vs 0 ms baseline</div></div>
    <div class="card"><div class="label">Tokens Saved</div><div class="val" id="tokensSaved">0</div><div class="sub" id="entriesCount">0 active vectors in SQLite</div></div>
    <div class="card"><div class="label">Cost Avoided</div><div class="val" id="costSaved">$0.00000</div><div class="sub" id="costInr">&#8377;0.0000 saved</div></div>
  </div>

  <div class="box">
    <div class="label" style="margin-bottom:10px;">Live Gateway Test Console (/v1/chat/completions)</div>
    <div class="row">
      <input id="promptInput" placeholder="Enter an LLM prompt to test exact hit, semantic hit, or model routing..." value="How do I reverse a linked list in Python?" />
      <button onclick="sendPrompt()">Send Request</button>
      <button class="sec" onclick="clearAll()">Reset Cache</button>
    </div>
    <div class="presets">
      <span class="chip" onclick="setPrompt('How do I reverse a linked list in Python?')">1. Cold Query (MISS)</span>
      <span class="chip" onclick="setPrompt('How do I reverse a linked list in Python?')">2. Identical Query (EXACT_HIT)</span>
      <span class="chip" onclick="setPrompt('Write Python code to flip a linked list')">3. Paraphrased Query (SEMANTIC_HIT)</span>
      <span class="chip" onclick="setPrompt('Architect a distributed Raft consensus algorithm to prevent deadlock')">4. Complex Prompt (Pro Tier)</span>
      <span class="chip" onclick="setPrompt('What is the weather in Bhubaneswar today?')">5. Volatile Query (BYPASS)</span>
    </div>
    <pre id="lastResp" style="background:#0b0f17;padding:12px;border-radius:8px;margin-top:12px;font-size:12px;color:#93c5fd;overflow-x:auto;">Click "Send Request" or any preset chip above to test the proxy...</pre>
  </div>

  <div class="box">
    <div class="label" style="margin-bottom:10px;">Recent Proxy Intercepts</div>
    <table>
      <thead><tr><th>Prompt</th><th>Cache Status</th><th>Similarity</th><th>Routed Model</th><th>Latency</th><th>Saved</th></tr></thead>
      <tbody id="logBody"></tbody>
    </table>
  </div>
</div>

<script>
function setPrompt(p) { document.getElementById('promptInput').value = p; sendPrompt(); }

async function sendPrompt() {
  const prompt = document.getElementById('promptInput').value.trim();
  if (!prompt) return;
  const res = await fetch('/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages: [{ role: 'user', content: prompt }] })
  });
  const data = await res.json();
  document.getElementById('lastResp').textContent = JSON.stringify(data, null, 2);
  refreshTelemetry();
}

async function clearAll() {
  await fetch('/api/cache/clear', { method: 'POST' });
  document.getElementById('lastResp').textContent = 'Cache and telemetry cleared.';
  refreshTelemetry();
}

async function refreshTelemetry() {
  const res = await fetch('/api/telemetry');
  const d = await res.json();
  const mode = d.live_llm_connected ? 'LIVE GEMINI API' : 'SIMULATED UPSTREAM';
  document.getElementById('backendBadge').textContent = `${d.embedder_backend} • ${mode}`;
  document.getElementById('hitRate').textContent = d.hit_rate_pct + '%';
  document.getElementById('hitSplit').textContent = `${d.exact_hits} Exact / ${d.semantic_hits} Semantic / ${d.misses} Miss`;
  document.getElementById('speedup').textContent = d.speedup_x + 'x';
  document.getElementById('latComp').textContent = `${Math.round(d.actual_latency_ms)} ms actual vs ${Math.round(d.baseline_latency_ms)} ms baseline`;
  document.getElementById('tokensSaved').textContent = d.tokens_saved.toLocaleString();
  document.getElementById('entriesCount').textContent = `${d.cached_entries} active vectors in SQLite`;
  document.getElementById('costSaved').textContent = '$' + d.cost_saved_usd.toFixed(5);
  document.getElementById('costInr').textContent = '₹' + d.cost_saved_inr.toFixed(4) + ' saved';

  const tbody = document.getElementById('logBody');
  tbody.innerHTML = d.recent_logs.map(l => `
    <tr>
      <td>${l.prompt}</td>
      <td><span class="tag ${l.status}">${l.status}</span></td>
      <td>${l.similarity ? l.similarity.toFixed(3) : '-'}</td>
      <td>${l.model}</td>
      <td>${l.latency_ms} ms</td>
      <td>$${l.saved_usd.toFixed(5)}</td>
    </tr>
  `).join('');
}
refreshTelemetry();
</script>
</body>
</html>"""
