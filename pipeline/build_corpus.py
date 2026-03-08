import os
import pickle

from dataset_loader import load_dataset
from preprocessing import preprocess_documents


OUTPUT_PATH = "models/metadata.pkl"


def build_corpus():

    print("Loading dataset...")
    documents, labels, label_names = load_dataset()

    print("Cleaning documents...")
    cleaned_docs = preprocess_documents(documents)

    metadata = {
        "documents": cleaned_docs,
        "labels": labels,
        "label_names": label_names
    }

    os.makedirs("models", exist_ok=True)

    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("Corpus saved to models/metadata.pkl")


if __name__ == "__main__":
    build_corpus()