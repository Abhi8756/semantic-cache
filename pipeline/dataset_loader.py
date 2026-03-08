from sklearn.datasets import fetch_20newsgroups


def load_dataset():
    """
    Load the 20 Newsgroups dataset.

    We deliberately remove headers, footers, and quoted replies because
    they introduce author identity and email chain artifacts rather than
    semantic topic information. The goal is to cluster documents by topic,
    not by writing style or metadata.
    """

    dataset = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes")
    )

    documents = dataset.data
    labels = dataset.target
    label_names = dataset.target_names

    print(f"Loaded {len(documents)} documents across {len(label_names)} categories.")

    return documents, labels, label_names


if __name__ == "__main__":
    docs, labels, names = load_dataset()
    print("Sample document:")
    print(docs[0][:500])