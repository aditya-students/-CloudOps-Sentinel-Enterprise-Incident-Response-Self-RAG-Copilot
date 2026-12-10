
import pytest

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    hit_rate_at_k,
    routing_accuracy,
    calculate_retrieval_metrics
)


def test_precision_at_k():
    retrieved = [
        "payments-high-cpu-runbook.md",
        "checkout-api-runbook.md",
        "deployment-rollback-sop.md"
    ]

    relevant = ["checkout-api-runbook.md"]

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)


def test_recall_at_k():
    retrieved = [
        "checkout-api-runbook.md"
    ]

    relevant = [
        "checkout-api-runbook.md",
        "deployment-rollback-sop.md"
    ]

    assert recall_at_k(retrieved, relevant, 5) == pytest.approx(0.5)


def test_reciprocal_rank():
    retrieved = [
        "payments-high-cpu-runbook.md",
        "checkout-api-runbook.md"
    ]

    relevant = ["checkout-api-runbook.md"]

    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_reciprocal_rank_no_match():
    retrieved = ["payments-high-cpu-runbook.md"]
    relevant = ["checkout-api-runbook.md"]

    assert reciprocal_rank(retrieved, relevant) == 0.0


def test_hit_rate():
    retrieved = [
        "payments-high-cpu-runbook.md",
        "checkout-api-runbook.md"
    ]

    relevant = ["checkout-api-runbook.md"]

    assert hit_rate_at_k(retrieved, relevant, 2) == 1.0


def test_hit_rate_no_match():
    retrieved = ["payments-high-cpu-runbook.md"]
    relevant = ["checkout-api-runbook.md"]

    assert hit_rate_at_k(retrieved, relevant, 1) == 0.0


def test_routing_accuracy():
    assert routing_accuracy(
        "Private Runbooks",
        "Private Runbooks"
    ) == 1.0

    assert routing_accuracy(
        "Internet Search",
        "Private Runbooks"
    ) == 0.0


def test_document_path_normalization():
    retrieved = [
        "D:\\Projects\\CloudOps\\documents\\checkout-api-runbook.md"
    ]

    relevant = ["checkout-api-runbook.md"]

    assert hit_rate_at_k(retrieved, relevant, 1) == 1.0


def test_duplicate_documents_are_ignored():
    retrieved = [
        "checkout-api-runbook.md",
        "checkout-api-runbook.md",
        "payments-high-cpu-runbook.md"
    ]

    relevant = ["checkout-api-runbook.md"]

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)


def test_complete_retrieval_metrics():
    retrieved = [
        "payments-high-cpu-runbook.md",
        "checkout-api-runbook.md"
    ]

    relevant = ["checkout-api-runbook.md"]

    metrics = calculate_retrieval_metrics(
        retrieved,
        relevant,
        k=2
    )

    assert metrics == {
        "precision_at_k": 0.5,
        "recall_at_k": 1.0,
        "mrr": 0.5,
        "hit_rate_at_k": 1.0
    }


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k([], [], 0)
