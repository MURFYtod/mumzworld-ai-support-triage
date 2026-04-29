from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class PolicyChunk:
    policy_id: str
    text: str


class PolicyRetriever:
    def __init__(self, policy_file: Path) -> None:
        self.policy_file = policy_file
        self.chunks = self._load_chunks()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.matrix = self.vectorizer.fit_transform([chunk.text for chunk in self.chunks])

    def _load_chunks(self) -> list[PolicyChunk]:
        raw = self.policy_file.read_text(encoding="utf-8")
        blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
        chunks: list[PolicyChunk] = []
        for block in blocks:
            lines = block.splitlines()
            first = lines[0].strip()
            if first.startswith("[") and "]" in first:
                policy_id = first[1 : first.index("]")]
                text = "\n".join(lines[1:]).strip()
            else:
                policy_id = f"policy_{len(chunks)+1}"
                text = block
            chunks.append(PolicyChunk(policy_id=policy_id, text=text))
        return chunks

    def retrieve(self, query: str, top_k: int = 3) -> list[PolicyChunk]:
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self.matrix).flatten()
        ranked = sorted(enumerate(sims), key=lambda t: t[1], reverse=True)[:top_k]
        return [self.chunks[i] for i, _ in ranked]
