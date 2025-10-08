from pathlib import Path
import pickle
import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

ARTIFACTS_DIR = Path("./artifacts")
KB_DIR = ARTIFACTS_DIR / "kb"

class KBStore:
    def __init__(self):
        self.kb_df = pd.read_parquet(KB_DIR / "kb_docs.parquet")
        self.index = faiss.read_index(str(KB_DIR / "faiss_ip.index"))
        self.embed_model_name = (KB_DIR / "embed_model.txt").read_text().strip()
        meta = pickle.load(open(KB_DIR / "faiss_meta.pkl", "rb"))
        self.normalize = meta.get("normalize", True)
        self.embedder = SentenceTransformer(self.embed_model_name)

    def encode(self, texts):
        emb = self.embedder.encode(texts, normalize_embeddings=self.normalize).astype("float32")
        return emb

    def retrieve(self, query: str, top_k: int = 5):
        q = self.encode([query])
        scores, idxs = self.index.search(q, top_k)
        hits = self.kb_df.iloc[idxs[0]].copy()
        hits["score"] = scores[0]
        return hits[["doc_id", "score", "pred", "true", "confidence", "end_idx", "text"]]
