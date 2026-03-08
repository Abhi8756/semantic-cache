import faiss
import numpy as np


class VectorStore:
    """
    FAISS-based vector store for semantic search.
    """

    def __init__(self, dimension):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)

    def add_embeddings(self, embeddings):
        """
        Add embeddings to the index.
        """
        embeddings = np.array(embeddings).astype("float32")

        # normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)

    def search(self, query_embedding, k=5):
        """
        Search the index for similar documents.
        """
        query_embedding = np.array([query_embedding]).astype("float32")
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, k)

        return scores[0], indices[0]

    def save(self, path):
        faiss.write_index(self.index, path)

    def load(self, path):
        self.index = faiss.read_index(path)