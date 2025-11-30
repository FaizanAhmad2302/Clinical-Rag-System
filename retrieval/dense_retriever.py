import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from numpy.linalg import norm


class DenseRetriever:
    def __init__(self, emb_path="data/processed/embeddings.npy",
                       meta_path="data/processed/meta.pkl",
                       model_name="sentence-transformers/all-MiniLM-L6-v2"):

        print("🔍 Loading embeddings...")
        self.embeddings = np.load(emb_path)

        print("📄 Loading metadata...")
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        print("🧠 Loading embedding model...")
        self.model = SentenceTransformer(model_name)


    # --------------------------------------
    # Compute similarity
    # --------------------------------------
    @staticmethod
    def cosine_similarity(a, b):
        return np.dot(a, b) / (norm(a) * norm(b) + 1e-10)


    # --------------------------------------
    # Embed Query
    # --------------------------------------
    def embed_query(self, query):
        return self.model.encode(query, normalize_embeddings=True)


    # --------------------------------------
    # Retrieve Top-K
    # --------------------------------------
    def retrieve(self, query, top_k=5):
        print("\n🔎 Retrieving top documents...")
        query_emb = self.embed_query(query)

        # Compute cosine similarity for each embedding
        scores = np.dot(self.embeddings, query_emb)

        # Get top-k indexes
        top_idx = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_idx:
            doc = self.meta[idx]
            score = float(scores[idx])
            results.append({
                "score": score,
                "text": doc["text"],
                "source": doc["source"],
                "disease": doc["disease"],
                "path": doc["path"]
            })

        return results
