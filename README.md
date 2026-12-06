# SpecCache ⚡
**Two-Tier Semantic LLM Caching Proxy, Volatility Guard & Complexity-Aware Model Router**

Built by **Genius Nishchal**

SpecCache is a lightweight, OpenAI-compatible local AI Gateway (`POST /v1/chat/completions`) that sits between applications or autonomous AI agents and upstream LLM APIs. It eliminates redundant token spend and multi-second inference latency by serving repeated or paraphrased prompts from local storage in milliseconds while routing novel queries to the optimal model tier.

## Architecture Pipeline

```text
Incoming Prompt (/v1/chat/completions)
        │
        ▼
┌───────────────────────────────┐
│ 1. Volatility & Bypass Guard  │──► Time-sensitive / "no-cache" ──► BYPASS to Fast LLM
└───────────────┬───────────────┘
                │ Cacheable
                ▼
┌───────────────────────────────┐
│ 2. Tier-1 Exact Hash Lookup   │──► SHA-256 Match (< 1 ms) ────────► EXACT_HIT (0 Tokens)
└───────────────┬───────────────┘
                │ Miss
                ▼
┌───────────────────────────────┐
│ 3. Tier-2 Vector Search       │──► 384-d Cosine >= 0.72 ──────────► SEMANTIC_HIT (0 Tokens)
└───────────────┬───────────────┘
                │ Miss
                ▼
┌───────────────────────────────┐
│ 4. Complexity Model Router    │──► Score < 0.55  ──► gemini-2.5-flash (Fast Tier)
│                               │──► Score >= 0.55 ──► gemini-2.5-pro   (Reasoning Tier)
└───────────────────────────────┘
