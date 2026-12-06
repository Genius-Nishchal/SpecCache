import hashlib
import re
import numpy as np

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on",
    "for", "with", "at", "by", "from", "up", "about", "into", "over", "after",
    "can", "you", "me", "please", "tell", "give", "show", "write", "how", "do",
    "i", "what", "explain", "create", "make"
}


class LocalEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.backend = "lexical-semantic-384d"
        self._onnx_model = None

        try:
            from fastembed import TextEmbedding
            self._onnx_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
            self.backend = "onnx-bge-small-en-v1.5"
        except Exception:
            self._onnx_model = None

    @staticmethod
    def normalize_text(text: str) -> str:
        text = text.lower().strip()
        synonyms = {
            r"\bflip\b": "reverse",
            r"\binvert\b": "reverse",
            r"\bbuild\b": "create",
            r"\bgenerate\b": "create",
            r"\bfix\b": "debug",
            r"\berror\b": "bug",
            r"\bexception\b": "bug",
            r"\bspeed up\b": "optimize",
            r"\bfaster\b": "optimize",
        }
        for pattern, replacement in synonyms.items():
            text = re.sub(pattern, replacement, text)
        text = re.sub(r"[^\w\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _project_hash(self, token: str, weight: float, vec: np.ndarray) -> None:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
        idx1 = int.from_bytes(digest[0:4], "little") % self.dim
        idx2 = int.from_bytes(digest[4:8], "little") % self.dim
        sign1 = 1.0 if (digest[8] & 1) == 0 else -1.0
        sign2 = 1.0 if (digest[9] & 1) == 0 else -1.0
        vec[idx1] += sign1 * weight
        vec[idx2] += sign2 * weight

    def encode(self, text: str) -> np.ndarray:
        if self._onnx_model is not None:
            emb = list(self._onnx_model.embed([text]))[0]
            norm = np.linalg.norm(emb)
            return (emb / norm if norm > 0 else emb).astype(np.float32)

        cleaned = self.normalize_text(text)
        vec = np.zeros(self.dim, dtype=np.float32)
        if not cleaned:
            return vec

        tokens = cleaned.split()
        content_tokens = [t for t in tokens if t not in STOPWORDS] or tokens

        for tok in content_tokens:
            self._project_hash(f"uni:{tok}", 2.0, vec)
            if len(tok) >= 4:
                for i in range(len(tok) - 3):
                    self._project_hash(f"chr:{tok[i:i+4]}", 0.65, vec)

        for i in range(len(content_tokens) - 1):
            pair = f"{content_tokens[i]}_{content_tokens[i+1]}"
            self._project_hash(f"bi:{pair}", 1.5, vec)

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec
