import json
import numpy as np
import pickle
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

DOCUMENTS_PATH = "data/processed/documents.jsonl"
EMB_PATH = "data/processed/embeddings.npy"
META_PATH = "data/processed/meta.pkl"

def load_documents():
    docs = []
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    return docs

def main():
    print("🔍 Loading documents...")
    docs = load_documents()
    texts = [doc["text"] for doc in docs]

    print("📦 Loading embedding model: all-MiniLM-L6-v2")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("⚙️ Generating embeddings...")
    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print("💾 Saving embeddings to:", EMB_PATH)
    np.save(EMB_PATH, embeddings)

    print("💾 Saving metadata to:", META_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(docs, f)

    print("🎉 Embeddings created successfully!")

if __name__ == "__main__":
    main()
