import re


def clean_text(text: str) -> str:
    """
    Minimal text cleaning.

    We avoid heavy preprocessing such as stemming or stopword removal
    because sentence embedding models rely on natural sentence structure.
    Excessive preprocessing often harms semantic representations.
    """

    # convert to lowercase
    text = text.lower()

    # remove multiple spaces
    text = re.sub(r"\s+", " ", text)

    # remove excessive punctuation
    text = re.sub(r"[^\w\s.,!?]", "", text)

    return text.strip()


def preprocess_documents(documents):
    """
    Apply cleaning to all documents.
    """

    cleaned_docs = []

    for doc in documents:
        cleaned = clean_text(doc)

        # skip extremely short documents
        if len(cleaned) > 30:
            cleaned_docs.append(cleaned)

    print(f"Documents after cleaning: {len(cleaned_docs)}")

    return cleaned_docs