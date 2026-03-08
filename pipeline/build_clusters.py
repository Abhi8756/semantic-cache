import numpy as np
import os
import pickle

from core.clustering import GMMClustering


EMBEDDINGS_PATH = "models/embeddings.npy"
GMM_PATH = "models/gmm_model.pkl"
CLUSTER_PROBS_PATH = "models/cluster_probs.npy"


def build_clusters():

    print("Loading embeddings...")
    embeddings = np.load(EMBEDDINGS_PATH)

    print(f"Embeddings shape: {embeddings.shape}")

    # choose cluster count
    n_clusters = 15

    clustering = GMMClustering(n_clusters=n_clusters)

    clustering.train(embeddings)

    print("Computing cluster probabilities...")
    cluster_probs = clustering.get_cluster_probabilities(embeddings)

    os.makedirs("models", exist_ok=True)

    print("Saving cluster probabilities...")
    np.save(CLUSTER_PROBS_PATH, cluster_probs)

    print("Saving GMM model...")
    clustering.save(GMM_PATH)

    print("Clustering pipeline complete.")


if __name__ == "__main__":
    build_clusters()