import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class SemanticCache:

    def __init__(self, similarity_threshold=0.85):

        self.similarity_threshold = similarity_threshold

        # cluster-partitioned cache
        self.cache_entries = {}

        self.hit_count = 0
        self.miss_count = 0

    def lookup(self, query_embedding, cluster_id):

        best_match = None
        best_score = -1

        # only check entries in this cluster
        entries = self.cache_entries.get(cluster_id, [])

        for entry in entries:

            score = cosine_similarity(
                [query_embedding],
                [entry["embedding"]]
            )[0][0]

            if score > best_score:
                best_score = score
                best_match = entry

        if best_score >= self.similarity_threshold:

            self.hit_count += 1

            return {
                "hit": True,
                "entry": best_match,
                "score": float(best_score)
            }

        self.miss_count += 1

        return {"hit": False}

    def add(self, query_text, embedding, result, cluster):

        if cluster not in self.cache_entries:
            self.cache_entries[cluster] = []

        self.cache_entries[cluster].append({
            "query_text": query_text,
            "embedding": embedding,
            "result": result
        })

    def stats(self):

        total = sum(len(v) for v in self.cache_entries.values())

        total_queries = self.hit_count + self.miss_count

        hit_rate = 0

        if total_queries > 0:
            hit_rate = self.hit_count / total_queries

        return {
            "total_entries": total,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate
        }

    def clear(self):

        self.cache_entries = {}
        self.hit_count = 0
        self.miss_count = 0