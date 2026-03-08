import os
import pickle
import numpy as np

from core.embedding_model import EmbeddingModel
from core.vector_store import VectorStore


METADATA_PATH = "models/metadata.pkl"
EMBEDDINGS_PATH = "models/embeddings.npy"
FAISS_PATH = "models/faiss_index.index"


def build_embeddings():

    print("Loading metadata...")
    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)

    documents = metadata["documents"]

    print("Loading embedding model...")
    model = EmbeddingModel()

    print("Generating embeddings...")
    embeddings = model.encode_documents(documents)

    embeddings = np.array(embeddings).astype("float32")

    os.makedirs("models", exist_ok=True)

    print("Saving embeddings...")
    np.save(EMBEDDINGS_PATH, embeddings)

    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    store = VectorStore(dimension)

    store.add_embeddings(embeddings)

    print("Saving FAISS index...")
    store.save(FAISS_PATH)

    print("Embedding pipeline complete.")


if __name__ == "__main__":
    build_embeddings()