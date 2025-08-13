import os, json, re
import numpy as np
from typing import List, Tuple
from dotenv import load_dotenv

load_dotenv()
BASE_DIR = os.path.dirname(__file__)
INDEX_DIR = os.path.join(BASE_DIR, "style_index")
MODEL_EMB = "text-embedding-3-small"

class StyleRetriever:
    def __init__(self):
        self.loaded = False
        self.vectors = None
        self.chunks: List[str] = []
        self.meta = None
        self._client = None

    def load(self) -> bool:
        # ✅ style_index.py 가 저장한 파일명과 일치
        emb_path = os.path.join(INDEX_DIR, "vecs.npy")
        meta_path = os.path.join(INDEX_DIR, "index.json")
        if not (os.path.exists(emb_path) and os.path.exists(meta_path)):
            return False
        self.vectors = np.load(emb_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.chunks = data["chunks"]
        self.meta = data["meta"]
        self.loaded = True
        return True

    def _client_ok(self) -> bool:
        if self._client:
            return True
        try:
            from openai import OpenAI
            self._client = OpenAI()
            return True
        except Exception:
            return False

    def _embed(self, text: str):
        if not self._client_ok():
            return None
        res = self._client.embeddings.create(model=MODEL_EMB, input=[text])
        return np.array(res.data[0].embedding, dtype=np.float32)

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        if not self.loaded and not self.load():
            return []
        q = self._embed(query)
        if q is None:
            return []
        A = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-8)
        qn = q / (np.linalg.norm(q) + 1e-8)
        sims = A @ qn
        idx = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in idx]

    # ── 노이즈 제거 & 길이 제한 ─────────────────────
    def _clean_style_text(self, s: str) -> str:
        CLEAN_PATTS = [
            r"\b재생\b", r"\b좋아요\b", r"\b공유\b", r"\b신고\b", r"\b댓글\b",
            r"\b접기/펴기\b", r"\b더보기\b", r"\b이웃추가\b", r"\b구독\b",
            r"\d{1,2}:\d{2}",             # 00:16
            r"https?://\S+",              # URL
            r"<[^>]+>",                   # HTML 태그
        ]
        text = s
        for p in CLEAN_PATTS:
            text = re.sub(p, " ", text)
        text = re.sub(r"[^\S\r\n]+", " ", text)
        return text.strip()

    def search_clean(self, query: str, k: int = 5, min_score: float = 0.35, max_snippet_len: int = 400):
        hits = self.search(query, k=k) or []
        cleaned = []
        for t, s in hits:
            if s < min_score:
                continue
            c = self._clean_style_text(t)
            if not c:
                continue
            if len(c) > max_snippet_len:
                c = c[:max_snippet_len].rstrip() + "…"
            cleaned.append((c, s))
        return cleaned

retriever = StyleRetriever()



