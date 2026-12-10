
import pytest

from evaluation.evaluator import (
    load_dataset,
    evaluate_case,
    aggregate_results,
)


def test_load_dataset():
    dataset = load_dataset()

    assert len(dataset) == 20
    assert all("id" in case for case in dataset)
    assert all("expected_documents" in case for case in dataset)


def test_evaluate_case():
    case = {
        "id": "CO_TEST",
        "question": "How do I troubleshoot checkout API errors?",
        "expected_route": "Private Runbooks",
        "expected_documents": ["checkout-api-runbook.md"],
    }

    result = evaluate_case(
        case=case,
        retrieved_documents=[
            "checkout-api-runbook.md",
            "payments-high-cpu-runbook.md",
        ],
        predicted_route="Private Runbooks",
        k=2,
    )

    assert result["routing_accuracy"] == 1.0
    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 1.0
    assert result["mrr"] == 1.0
    assert result["hit_rate_at_k"] == 1.0


def test_aggregate_results():
    results = [
        {
            "precision_at_k": 0.5,
            "recall_at_k": 1.0,
            "mrr": 1.0,
            "hit_rate_at_k": 1.0,
            "routing_accuracy": 1.0,
        },
        {
            "precision_at_k": 1.0,
            "recall_at_k": 0.5,
            "mrr": 0.5,
            "hit_rate_at_k": 1.0,
            "routing_accuracy": 0.0,
        },
    ]

    summary = aggregate_results(results)

    assert summary["total_cases"] == 2
    assert summary["metrics"]["precision_at_k"] == 0.75
    assert summary["metrics"]["recall_at_k"] == 0.75
    assert summary["metrics"]["mrr"] == 0.75
    assert summary["metrics"]["hit_rate_at_k"] == 1.0
    assert summary["metrics"]["routing_accuracy"] == 0.5


def test_aggregate_empty_results():
    with pytest.raises(ValueError):
        aggregate_results([])
