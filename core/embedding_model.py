from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Wrapper around sentence-transformers model.
    Using all-MiniLM-L6-v2 because it is lightweight (384-dim)
    and optimized for semantic similarity tasks.
    """

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode_documents(self, documents):
        """
        Encode a list of documents into embeddings.
        """
        embeddings = self.model.encode(
            documents,
            batch_size=64,
            show_progress_bar=True
        )
        return embeddings

    def encode_query(self, query):
        """
        Encode a single query.
        """
        return self.model.encode([query])[0]