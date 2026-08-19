import numpy as np

from sentence_transformers import SentenceTransformer

from knowledge_base import KNOWLEDGE_BASE


EMBEDDING_MODEL = "all-MiniLM-L6-v2"


_model = None
_embeddings = None


def load_embedding_model():

    global _model

    if _model is None:
        _model = SentenceTransformer(
            EMBEDDING_MODEL
        )

    return _model


def create_embeddings():

    global _embeddings

    model = load_embedding_model()

    documents = [
        item["content"]
        for item in KNOWLEDGE_BASE
    ]

    _embeddings = model.encode(
        documents,
        normalize_embeddings=True
    )

    return _embeddings


def retrieve_documents(
    query,
    top_k=3,
    threshold=0.55
):

    global _embeddings

    model = load_embedding_model()

    if _embeddings is None:
        create_embeddings()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = np.dot(
        _embeddings,
        query_embedding
    )

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        score = float(scores[index])

        if score >= threshold:

            results.append(
                {
                    "document": KNOWLEDGE_BASE[index],
                    "score": score
                }
            )

    return results