"""Knowledge base loading and TF-IDF retrieval."""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"


def load_kb(path: Path = KB_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


KB = load_kb()
_docs = [" ".join(e["question_variants"]) + " " + e["draft_answer"] for e in KB]
_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
_matrix = _vectorizer.fit_transform(_docs)


def retrieve_top(query: str) -> tuple[dict, float]:
    """Return (top entry, cosine score). Always returns the top match."""
    sims = cosine_similarity(_vectorizer.transform([query]), _matrix)[0]
    i = int(sims.argmax())
    return KB[i], float(sims[i])
