
import json
from pathlib import Path
from datetime import datetime, timezone

from evaluation.metrics import (
    calculate_retrieval_metrics,
    routing_accuracy,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = (
    PROJECT_ROOT / "evaluation" / "datasets" / "cloudops_test_dataset.json"
)
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def load_dataset(dataset_path=DEFAULT_DATASET):
    """Load and validate the evaluation dataset."""
    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if isinstance(dataset, dict):
        dataset = dataset.get("test_cases")

    if not isinstance(dataset, list):
        raise ValueError(
        "Dataset must contain a list of test cases under 'test_cases'."
    )

    required_fields = {
        "id",
        "question",
        "expected_route",
        "expected_documents",
    }

    for index, case in enumerate(dataset):
        missing = required_fields - case.keys()
        if missing:
            raise ValueError(
                f"Dataset case at index {index} is missing: {sorted(missing)}"
            )

    return dataset


def evaluate_case(case, retrieved_documents, predicted_route, k=5):
    """Evaluate retrieval and routing for one test case."""
    expected_documents = case["expected_documents"]

    retrieval_metrics = calculate_retrieval_metrics(
        retrieved_docs=retrieved_documents,
        relevant_docs=expected_documents,
        k=k,
    )

    route_score = routing_accuracy(
        predicted_route=predicted_route,
        expected_route=case["expected_route"],
    )

    return {
        "id": case["id"],
        "question": case["question"],
        "expected_route": case["expected_route"],
        "predicted_route": predicted_route,
        "routing_accuracy": route_score,
        "expected_documents": expected_documents,
        "retrieved_documents": retrieved_documents,
        **retrieval_metrics,
    }


def aggregate_results(results):
    """Calculate average metrics across evaluated cases."""
    if not results:
        raise ValueError("No evaluation results to aggregate.")

    metric_names = [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "hit_rate_at_k",
        "routing_accuracy",
    ]

    averages = {}

    for metric in metric_names:
        averages[metric] = round(
            sum(result[metric] for result in results) / len(results),
            4,
        )

    return {
        "total_cases": len(results),
        "metrics": averages,
    }


def save_report(results, summary, output_dir=DEFAULT_RESULTS_DIR):
    """Save detailed results and aggregate summary as JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "results": results,
    }

    output_path = output_dir / f"evaluation_{timestamp}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return output_path


def run_evaluation(predictions, dataset_path=DEFAULT_DATASET, k=5):
    """
    Evaluate supplied predictions against the dataset.

    predictions format:
    {
        "CO001": {
            "retrieved_documents": ["checkout-api-runbook.md"],
            "predicted_route": "Private Runbooks"
        }
    }
    """
    dataset = load_dataset(dataset_path)
    results = []

    for case in dataset:
        prediction = predictions.get(case["id"])

        if prediction is None:
            raise ValueError(
                f"Missing prediction for evaluation case: {case['id']}"
            )

        retrieved_documents = prediction.get("retrieved_documents", [])
        predicted_route = prediction.get("predicted_route", "")

        results.append(
            evaluate_case(
                case=case,
                retrieved_documents=retrieved_documents,
                predicted_route=predicted_route,
                k=k,
            )
        )

    summary = aggregate_results(results)
    report_path = save_report(results, summary)

    return {
        "summary": summary,
        "report_path": str(report_path),
        "results": results,
    }
