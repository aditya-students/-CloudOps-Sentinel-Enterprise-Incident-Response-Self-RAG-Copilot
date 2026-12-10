
from typing import Sequence
from pathlib import Path


def normalize_document_name(name: str) -> str:
    """
    Normalize document paths so that comparisons work
    regardless of whether metadata contains a full path.
    """
    return Path(str(name).replace("\\", "/")).name.lower().strip()


def precision_at_k(
    retrieved_docs: Sequence[str],
    relevant_docs: Sequence[str],
    k: int = 5
) -> float:
    """
    Precision@K = Relevant retrieved documents / K

    Duplicate retrieved documents are ignored.
    Missing results count as non-relevant positions.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = {normalize_document_name(d) for d in relevant_docs}

    retrieved = []
    seen = set()

    for doc in retrieved_docs:
        name = normalize_document_name(doc)

        if name and name not in seen:
            retrieved.append(name)
            seen.add(name)

    top_k = retrieved[:k]

    hits = sum(1 for doc in top_k if doc in relevant)

    return hits / k


def recall_at_k(
    retrieved_docs: Sequence[str],
    relevant_docs: Sequence[str],
    k: int = 5
) -> float:
    """
    Recall@K = Relevant retrieved documents / Total relevant documents
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = {normalize_document_name(d) for d in relevant_docs}

    if not relevant:
        return 0.0

    retrieved = []
    seen = set()

    for doc in retrieved_docs:
        name = normalize_document_name(doc)

        if name and name not in seen:
            retrieved.append(name)
            seen.add(name)

    top_k = set(retrieved[:k])

    hits = len(top_k.intersection(relevant))

    return hits / len(relevant)


def reciprocal_rank(
    retrieved_docs: Sequence[str],
    relevant_docs: Sequence[str]
) -> float:
    """
    Reciprocal Rank = 1 / Rank of first relevant result.

    Returns zero if no relevant result is found.
    """
    relevant = {normalize_document_name(d) for d in relevant_docs}

    if not relevant:
        return 0.0

    seen = set()
    rank = 0

    for doc in retrieved_docs:
        name = normalize_document_name(doc)

        if not name or name in seen:
            continue

        seen.add(name)
        rank += 1

        if name in relevant:
            return 1.0 / rank

    return 0.0


def hit_rate_at_k(
    retrieved_docs: Sequence[str],
    relevant_docs: Sequence[str],
    k: int = 5
) -> float:
    """
    Hit Rate@K = 1 if at least one relevant document is retrieved,
    otherwise 0.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = {normalize_document_name(d) for d in relevant_docs}

    retrieved = {
        normalize_document_name(doc)
        for doc in retrieved_docs[:k]
    }

    retrieved.discard("")

    return float(bool(retrieved.intersection(relevant)))


def routing_accuracy(
    predicted_route: str,
    expected_route: str
) -> float:
    """
    Routing accuracy for an individual test case.
    """
    return float(
        str(predicted_route).strip().lower()
        == str(expected_route).strip().lower()
    )


def calculate_retrieval_metrics(
    retrieved_docs: Sequence[str],
    relevant_docs: Sequence[str],
    k: int = 5
) -> dict:
    """
    Calculate all retrieval metrics for one test case.
    """
    return {
        "precision_at_k": round(
            precision_at_k(retrieved_docs, relevant_docs, k), 4
        ),
        "recall_at_k": round(
            recall_at_k(retrieved_docs, relevant_docs, k), 4
        ),
        "mrr": round(
            reciprocal_rank(retrieved_docs, relevant_docs), 4
        ),
        "hit_rate_at_k": round(
            hit_rate_at_k(retrieved_docs, relevant_docs, k), 4
        )
    }
