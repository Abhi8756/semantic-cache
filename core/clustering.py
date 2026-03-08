import numpy as np
from sklearn.mixture import GaussianMixture
import pickle


class GMMClustering:
    """
    Soft clustering using Gaussian Mixture Models.

    Each document receives a probability distribution across clusters.
    """

    def __init__(self, n_clusters=15):
        self.n_clusters = n_clusters
        self.model = GaussianMixture(
            n_components=n_clusters,
            covariance_type="diag",
            random_state=42
        )

    def train(self, embeddings):
        """
        Train the GMM on document embeddings.
        """
        print("Training Gaussian Mixture Model...")
        self.model.fit(embeddings)

    def get_cluster_probabilities(self, embeddings):
        """
        Return probability distribution for each document.
        """
        probs = self.model.predict_proba(embeddings)
        return probs

    def get_dominant_clusters(self, probs):
        """
        Return dominant cluster for each document.
        """
        return np.argmax(probs, axis=1)

    def predict_query_cluster(self, query_embedding):
        """
        Predict cluster distribution for a query.
        """
        query_embedding = query_embedding.reshape(1, -1)
        probs = self.model.predict_proba(query_embedding)
        return probs[0]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.model = pickle.load(f)