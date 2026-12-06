import hashlib
import sqlite3
import time
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from embedder import LocalEmbedder


@dataclass
class CacheLookupResult:
    status: str
    response: Optional[str]
    model_used: Optional[str]
    similarity: float
    matched_prompt: Optional[str]
    lookup_ms: float
    tokens_saved: int
    cost_saved_usd: float


class SpecCacheEngine:
    def __init__(
        self,
        db_path: str = "speccache.db",
        similarity_threshold: float = 0.72,
        default_ttl_sec: int = 3600,
        max_entries: int = 5000,
    ):
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold
        self.default_ttl_sec = default_ttl_sec
        self.max_entries = max_entries
        self.embedder = LocalEmbedder(dim=384)

        self._exact_index: Dict[str, int] = {}
        self._ids: List[int] = []
        self._prompts: List[str] = []
        self._responses: List[str] = []
        self._models: List[str] = []
        self._tokens: List[int] = []
        self._costs: List[float] = []
        self._expires_at: List[float] = []
        self._vectors: Optional[np.ndarray] = None

        self._init_db()
        self._reload_memory_index()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt_hash TEXT UNIQUE NOT NULL,
                    raw_prompt TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    tokens_est INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _hash_prompt(prompt: str) -> str:
        clean = " ".join(prompt.lower().strip().split())
        return hashlib.sha256(clean.encode("utf-8")).hexdigest()

    def _reload_memory_index(self) -> None:
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache_entries WHERE expires_at <= ?", (now,))
            rows = conn.execute(
                """
                SELECT id, prompt_hash, raw_prompt, response_text, model_used,
                       embedding, tokens_est, cost_usd, expires_at
                FROM cache_entries
                ORDER BY id ASC
                """
            ).fetchall()

        self._exact_index.clear()
        self._ids.clear()
        self._prompts.clear()
        self._responses.clear()
        self._models.clear()
        self._tokens.clear()
        self._costs.clear()
        self._expires_at.clear()

        vecs = []
        for idx, row in enumerate(rows):
            row_id, p_hash, raw_p, resp, model, emb_blob, toks, cost, exp = row
            self._exact_index[p_hash] = idx
            self._ids.append(row_id)
            self._prompts.append(raw_p)
            self._responses.append(resp)
            self._models.append(model)
            self._tokens.append(toks)
            self._costs.append(cost)
            self._expires_at.append(exp)
            vecs.append(np.frombuffer(emb_blob, dtype=np.float32))

        self._vectors = np.vstack(vecs) if vecs else None

    def _record_hit(self, row_id: int) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE cache_entries SET hit_count = hit_count + 1 WHERE id = ?",
                (row_id,),
            )
            conn.commit()

    def lookup(self, prompt: str, threshold: Optional[float] = None) -> CacheLookupResult:
        t0 = time.perf_counter()
        active_thresh = threshold if threshold is not None else self.similarity_threshold
        now = time.time()
        p_hash = self._hash_prompt(prompt)

        if p_hash in self._exact_index:
            idx = self._exact_index[p_hash]
            if self._expires_at[idx] > now:
                self._record_hit(self._ids[idx])
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return CacheLookupResult(
                    status="EXACT_HIT",
                    response=self._responses[idx],
                    model_used=self._models[idx],
                    similarity=1.0,
                    matched_prompt=self._prompts[idx],
                    lookup_ms=round(elapsed_ms, 3),
                    tokens_saved=self._tokens[idx],
                    cost_saved_usd=self._costs[idx],
                )

        if self._vectors is not None and len(self._ids) > 0:
            q_vec = self.embedder.encode(prompt)
            scores = self._vectors @ q_vec
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])

            if best_score >= active_thresh and self._expires_at[best_idx] > now:
                self._record_hit(self._ids[best_idx])
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return CacheLookupResult(
                    status="SEMANTIC_HIT",
                    response=self._responses[best_idx],
                    model_used=self._models[best_idx],
                    similarity=round(best_score, 4),
                    matched_prompt=self._prompts[best_idx],
                    lookup_ms=round(elapsed_ms, 3),
                    tokens_saved=self._tokens[best_idx],
                    cost_saved_usd=self._costs[best_idx],
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CacheLookupResult(
            status="MISS",
            response=None,
            model_used=None,
            similarity=0.0,
            matched_prompt=None,
            lookup_ms=round(elapsed_ms, 3),
            tokens_saved=0,
            cost_saved_usd=0.0,
        )

    def store(
        self,
        prompt: str,
        response: str,
        model_used: str,
        tokens_est: int,
        cost_usd: float,
        ttl_sec: Optional[int] = None,
    ) -> None:
        now = time.time()
        expires_at = now + (ttl_sec if ttl_sec is not None else self.default_ttl_sec)
        p_hash = self._hash_prompt(prompt)
        vec = self.embedder.encode(prompt).astype(np.float32)

        with sqlite3.connect(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]
            if count >= self.max_entries:
                conn.execute(
                    """
                    DELETE FROM cache_entries
                    WHERE id IN (
                        SELECT id FROM cache_entries ORDER BY hit_count ASC, created_at ASC LIMIT 1
                    )
                    """
                )

            conn.execute(
                """
                INSERT OR REPLACE INTO cache_entries
                (prompt_hash, raw_prompt, response_text, model_used, embedding,
                 tokens_est, cost_usd, hit_count, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    p_hash,
                    prompt.strip(),
                    response,
                    model_used,
                    vec.tobytes(),
                    tokens_est,
                    cost_usd,
                    now,
                    expires_at,
                ),
            )
            conn.commit()

        self._reload_memory_index()

    def clear(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache_entries")
            conn.commit()
        self._reload_memory_index()
