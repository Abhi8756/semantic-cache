import numpy as np
import pickle

from core.embedding_model import EmbeddingModel
from core.vector_store import VectorStore
from core.clustering import GMMClustering
from core.semantic_cache import SemanticCache


class RetrievalEngine:

    def __init__(self):

        print("Loading models...")

        # load metadata
        with open("models/metadata.pkl", "rb") as f:
            metadata = pickle.load(f)

        self.documents = metadata["documents"]

        # load embeddings
        self.embeddings = np.load("models/embeddings.npy")

        # embedding model
        self.embedding_model = EmbeddingModel()

        # FAISS vector store
        dimension = self.embeddings.shape[1]
        self.vector_store = VectorStore(dimension)
        self.vector_store.load("models/faiss_index.index")

        # clustering model
        self.clustering = GMMClustering()
        self.clustering.load("models/gmm_model.pkl")

        # semantic cache
        self.cache = SemanticCache(similarity_threshold=0.85)

        print("System ready.")

    def search_documents(self, query_embedding, k=3):

        scores, indices = self.vector_store.search(query_embedding, k)

        results = []

        for i, score in zip(indices, scores):

            results.append({
                "document": self.documents[i][:300],
                "score": float(score)
            })

        return results

    def query(self, query_text):

        # embed query
        query_embedding = self.embedding_model.encode_query(query_text)

        # predict cluster
        cluster_probs = self.clustering.predict_query_cluster(query_embedding)

        dominant_cluster = int(np.argmax(cluster_probs))

        # check semantic cache
        cache_result = self.cache.lookup(query_embedding, dominant_cluster)

        if cache_result["hit"]:

            entry = cache_result["entry"]

            return {
                "query": query_text,
                "cache_hit": True,
                "matched_query": entry["query_text"],
                "similarity_score": cache_result["score"],
                "result": entry["result"],
                "dominant_cluster": dominant_cluster
            }

        # cache miss → retrieve documents
        results = self.search_documents(query_embedding)

        # store in cache
        self.cache.add(
            query_text=query_text,
            embedding=query_embedding,
            result=results,
            cluster=dominant_cluster
        )

        return {
            "query": query_text,
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "result": results,
            "dominant_cluster": dominant_cluster
        }