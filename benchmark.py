import asyncio
import os
import random
import uuid
from cache_engine import SpecCacheEngine
from router import SpecRouter

WORKLOAD = [
    ("How do I reverse a linked list in Python?", "Use three pointers prev, curr, next to reverse links in O(N) time."),
    ("Write Python code to flip a linked list", None),
    ("Explain TCP Tahoe congestion control", "TCP Tahoe uses slow start, congestion avoidance, and fast retransmit."),
    ("How does TCP Tahoe handle packet loss?", None),
    ("What is Booth's multiplication algorithm?", "Booth's algorithm multiplies signed binary numbers using two's complement."),
    ("Explain Booth algorithm for signed binary multiplication", None),
    ("Difference between paging and segmentation in OS", "Paging uses fixed-size frames; segmentation uses variable logical blocks."),
    ("Compare OS paging vs segmentation memory management", None),
    ("Architect a distributed Raft consensus system to prevent deadlock", "Use randomized election timeouts, monotonic terms, and quorum commits."),
    ("What is the weather in Bhubaneswar today?", None),
]


async def run_benchmark(total_requests: int = 500):
    bench_db = f"bench_{uuid.uuid4().hex[:8]}.db"
    cache = SpecCacheEngine(db_path=bench_db, similarity_threshold=0.72)
    router = SpecRouter()

    exact = semantic = miss = bypass = 0
    latencies = []
    baseline_ms = 0.0
    tokens_saved = 0
    cost_saved = 0.0

    random.seed(42)
    for _ in range(total_requests):
        prompt, _ = random.choice(WORKLOAD)
        decision = router.analyze(prompt)
        if not decision.cacheable:
            bypass += 1
            latencies.append(240.0)
            baseline_ms += 240.0
            continue

        hit = cache.lookup(prompt)
        if hit.status == "EXACT_HIT":
            exact += 1
            latencies.append(hit.lookup_ms)
            baseline_ms += 240.0
            tokens_saved += hit.tokens_saved
            cost_saved += hit.cost_saved_usd
        elif hit.status == "SEMANTIC_HIT":
            semantic += 1
            latencies.append(hit.lookup_ms)
            baseline_ms += 240.0
            tokens_saved += hit.tokens_saved
            cost_saved += hit.cost_saved_usd
        else:
            miss += 1
            sim_ms = 420.0 if decision.selected_model == "gemini-2.5-pro" else 240.0
            toks = 220 if decision.selected_model == "gemini-2.5-pro" else 130
            cost = round(toks * (0.0000035 if "pro" in decision.selected_model else 0.0000004), 6)
            cache.store(prompt, f"Cached answer for: {prompt}", decision.selected_model, toks, cost)
            latencies.append(sim_ms)
            baseline_ms += sim_ms

    latencies.sort()
    p50 = latencies[int(0.50 * len(latencies))]
    p95 = latencies[int(0.95 * len(latencies))]
    hit_rate = ((exact + semantic) / total_requests) * 100.0
    actual_ms = sum(latencies)
    speedup = baseline_ms / actual_ms

    del cache
    try:
        if os.path.exists(bench_db):
            os.remove(bench_db)
    except OSError:
        pass

    print("\n=== SpecCache 500-Request Traffic Replay Benchmark ===")
    print(f"Total Requests : {total_requests}")
    print(f"Exact Hits     : {exact}")
    print(f"Semantic Hits  : {semantic}")
    print(f"Cache Misses   : {miss}")
    print(f"Bypassed       : {bypass}")
    print(f"Hit Rate       : {hit_rate:.1f}%")
    print(f"p50 Latency    : {p50:.3f} ms")
    print(f"p95 Latency    : {p95:.3f} ms")
    print(f"Total Speedup  : {speedup:.2f}x ({actual_ms/1000:.2f}s vs {baseline_ms/1000:.2f}s baseline)")
    print(f"Tokens Saved   : {tokens_saved:,}")
    print(f"Cost Avoided   : ${cost_saved:.5f} (INR {cost_saved * 84.5:.2f})\n")


if __name__ == "__main__":
    asyncio.run(run_benchmark(500))
