
import argparse
import asyncio
import json
import statistics
import time
import uuid
import sys

from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import instructor
from openai import OpenAI

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)

from src.config import get_settings
from src.self_rag import run_self_rag


DATASET_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "datasets"
    / "cloudops_test_dataset.json"
)

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def load_dataset():
    """Load and validate the evaluation dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    test_cases = dataset.get("test_cases")

    if not isinstance(test_cases, list) or not test_cases:
        raise ValueError(
            "Dataset contains no valid test cases."
        )

    for case in test_cases:
        required_fields = [
            "id",
            "question",
            "ground_truth",
        ]

        for field in required_fields:
            if not case.get(field):
                raise ValueError(
                    f"Test case {case.get('id')} "
                    f"is missing {field}."
                )

    return dataset


def initialize_metrics():
    """Initialize Groq and HuggingFace adapters for RAGAS."""

    settings = get_settings()

    client = OpenAI(
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    llm = llm_factory(
        model=settings.groq_model,
        provider="openai",
        client=client,
        mode=instructor.Mode.MD_JSON,
        max_tokens=4096,
        temperature=0.0,
        top_p=0.1,
    )

    embeddings = HuggingFaceEmbeddings(
        model=settings.embedding_model
    )

    metrics = {
        "faithfulness": Faithfulness(llm=llm),

        "answer_relevancy": AnswerRelevancy(
            llm=llm,
            embeddings=embeddings,
        ),

        "context_precision": ContextPrecision(llm=llm),

        "context_recall": ContextRecall(llm=llm),
    }

    return metrics


async def score_metric(metric, **kwargs):
    """Run one RAGAS metric and return its numeric score."""

    result = await metric.ascore(**kwargs)

    return float(result.value)


def determine_retrieval_status(response, retrieval_contexts, answer_contexts):
    """Identify what happened during retrieval and relevance filtering."""

    if not retrieval_contexts:
        if response.get("route") == "General Knowledge":
            return "retrieval_not_attempted"

        return "no_documents_retrieved"

    if not answer_contexts:
        return "all_documents_filtered"

    return "documents_available"


async def evaluate_case(case, metrics):
    """Run Self-RAG and evaluate one test case."""

    case_id = case["id"]
    question = case["question"]
    ground_truth = case["ground_truth"]

    print(f"\nEvaluating {case_id}: {question}")

    started_at = time.perf_counter()

    try:
        response = run_self_rag(
            question=question,
            thread_id=f"ragas-{case_id}-{uuid.uuid4().hex[:8]}",
            include_eval_data=True,
        )

    except Exception as exc:
        latency = time.perf_counter() - started_at

        return {
            "id": case_id,
            "question": question,
            "status": "failed",
            "error": (
                f"Self-RAG error: "
                f"{type(exc).__name__}: {exc}"
            ),
            "scores": {},
            "metric_errors": {},
            "metric_skips": {},
            "retrieval_status": "self_rag_failed",
            "latency_seconds": round(latency, 3),
        }

    answer = response.get("answer", "") or ""

    # Context actually used by Self-RAG after relevance grading.
    answer_contexts = response.get("contexts", []) or []

    # Initial retrieved chunks before relevance filtering.
    retrieval_contexts = response.get("retrieval_contexts", []) or []

    retrieval_status = determine_retrieval_status(
        response,
        retrieval_contexts,
        answer_contexts,
    )

    scores = {}
    metric_errors = {}
    metric_skips = {}

    metric_inputs = {
        "faithfulness": {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": answer_contexts,
        },

        "answer_relevancy": {
            "user_input": question,
            "response": answer,
        },

        "context_precision": {
            "user_input": question,
            "reference": ground_truth,
            "retrieved_contexts": retrieval_contexts,
        },

        "context_recall": {
            "user_input": question,
            "retrieved_contexts": retrieval_contexts,
            "reference": ground_truth,
        },
    }

    # Run metrics sequentially and validate inputs first.
    for metric_name, metric in metrics.items():

        # Faithfulness requires answer-generation contexts.
        if metric_name == "faithfulness" and not answer_contexts:
            scores[metric_name] = None

            metric_skips[metric_name] = (
                "No answer contexts available after relevance filtering."
            )

            print(
                f"  {metric_name} skipped: "
                "no answer contexts"
            )
            continue

        # Context Precision and Recall require retrieved documents.
        if (
            metric_name in (
                "context_precision",
                "context_recall",
            )
            and not retrieval_contexts
        ):
            scores[metric_name] = None

            metric_skips[metric_name] = (
                "No documents were retrieved from the knowledge base."
            )

            print(
                f"  {metric_name} skipped: "
                "no retrieved documents"
            )
            continue

        # Answer-based metrics require a generated answer.
        if (
            metric_name in (
                "faithfulness",
                "answer_relevancy",
            )
            and not answer.strip()
        ):
            scores[metric_name] = None

            metric_skips[metric_name] = (
                "Generated answer is empty."
            )

            print(
                f"  {metric_name} skipped: "
                "empty answer"
            )
            continue

        try:
            scores[metric_name] = await score_metric(
                metric,
                **metric_inputs[metric_name],
            )

            print(
                f"  {metric_name}: "
                f"{scores[metric_name]:.4f}"
            )

        except Exception as exc:
            scores[metric_name] = None

            metric_errors[metric_name] = (
                f"{type(exc).__name__}: {exc}"
            )

            print(
                f"  {metric_name} failed: {exc}"
            )

    latency = time.perf_counter() - started_at

    return {
        "id": case_id,
        "question": question,
        "status": "completed",

        "route": response.get("route"),
        "used_web_search": response.get("used_web_search"),
        "support_status": response.get("support_status"),
        "usefulness": response.get("usefulness"),

        "answer": answer,

        # Context actually used to generate the answer.
        "answer_contexts": answer_contexts,

        # Initial retrieved chunks before relevance filtering.
        "retrieval_contexts": retrieval_contexts,

        "retrieval_status": retrieval_status,

        "scores": scores,
        "metric_errors": metric_errors,
        "metric_skips": metric_skips,

        "context_counts": {
            "answer_contexts": len(answer_contexts),
            "retrieval_contexts": len(retrieval_contexts),
        },

        "latency_seconds": round(latency, 3),

        "sources": response.get("sources", []),
    }


def calculate_summary(results):
    """Calculate averages and evaluation failure statistics."""

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    summary = {
        "total_cases": len(results),

        "completed_cases": sum(
            result.get("status") == "completed"
            for result in results
        ),

        "failed_cases": sum(
            result.get("status") == "failed"
            for result in results
        ),

        "retrieval_status": {
            "documents_available": sum(
                result.get("retrieval_status")
                == "documents_available"
                for result in results
            ),

            "no_documents_retrieved": sum(
                result.get("retrieval_status")
                == "no_documents_retrieved"
                for result in results
            ),

            "all_documents_filtered": sum(
                result.get("retrieval_status")
                == "all_documents_filtered"
                for result in results
            ),

            "retrieval_not_attempted": sum(
                result.get("retrieval_status")
                == "retrieval_not_attempted"
                for result in results
            ),

            "self_rag_failed": sum(
                result.get("retrieval_status")
                == "self_rag_failed"
                for result in results
            ),
        },

        "metrics": {},
    }

    for metric_name in metric_names:

        values = [
            result.get("scores", {}).get(metric_name)
            for result in results
        ]

        valid_values = [
            value
            for value in values
            if value is not None
        ]

        failed_count = sum(
            metric_name in result.get("metric_errors", {})
            for result in results
        )

        skipped_count = sum(
            metric_name in result.get("metric_skips", {})
            for result in results
        )

        not_evaluated_count = sum(
            result.get("status") == "failed"
            or (
                metric_name not in result.get("scores", {})
                and metric_name not in result.get("metric_errors", {})
                and metric_name not in result.get("metric_skips", {})
            )
            for result in results
        )

        summary["metrics"][metric_name] = {
            "average": (
                round(statistics.mean(valid_values), 4)
                if valid_values else None
            ),

            "successful_evaluations": len(valid_values),
            "failed_evaluations": failed_count,
            "skipped_evaluations": skipped_count,
            "not_evaluated": not_evaluated_count,
        }

    latencies = [
        result["latency_seconds"]
        for result in results
        if result.get("latency_seconds") is not None
    ]

    summary["average_latency_seconds"] = (
        round(statistics.mean(latencies), 3)
        if latencies else None
    )

    return summary



async def run_evaluation(limit=None, resume=False):
    """Execute RAGAS evaluation with incremental saving and resume support."""

    dataset = load_dataset()
    test_cases = dataset["test_cases"]

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be greater than zero.")

        test_cases = test_cases[:limit]

    print("=" * 60)
    print("CLOUDOPS SENTINEL - RAGAS EVALUATION")
    print("=" * 60)

    print(f"Dataset version: {dataset.get('version')}")
    print(f"Total test cases: {len(test_cases)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    report_path = (
        RESULTS_DIR / f"ragas_evaluation_{timestamp}.json"
    )

    results_by_id = {}

    # Load the latest report when resume is requested.
    if resume:
        previous_reports = sorted(
            RESULTS_DIR.glob("ragas_evaluation_*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )

        if not previous_reports:
            raise FileNotFoundError(
                "No previous RAGAS report found to resume."
            )

        previous_path = previous_reports[0]

        print(f"\nResuming from: {previous_path}")

        with previous_path.open("r", encoding="utf-8") as file:
            previous_report = json.load(file)

        if (
            previous_report.get("dataset_version")
            != dataset.get("version")
            or previous_report.get("dataset_name")
            != dataset.get("dataset_name")
        ):
            raise ValueError(
                "Previous report belongs to a different dataset."
            )

        for result in previous_report.get("results", []):
            case_id = result.get("id") or result.get("case_id")

            if case_id:
                result["id"] = case_id
                results_by_id[case_id] = result

        # Continue updating the same report.
        report_path = previous_path

        print(
            f"Previously saved cases: {len(results_by_id)}"
        )

    print("\nInitializing RAGAS metrics...")

    metrics = initialize_metrics()

    print("All four metrics initialized successfully.")

    settings = get_settings()

    def is_rate_limit_error(result):
        """Identify Groq rate-limit errors."""

        error_messages = []

        if result.get("error"):
            error_messages.append(str(result["error"]))

        error_messages.extend(
            str(error)
            for error in result.get("metric_errors", {}).values()
        )

        combined_error = " ".join(error_messages).lower()

        return (
            "429" in combined_error
            or "ratelimiterror" in combined_error
            or "rate limit" in combined_error
            or "rate_limit_exceeded" in combined_error
        )

    def save_report(status):
        """Save the current evaluation progress."""

        ordered_results = [
            results_by_id[case["id"]]
            for case in test_cases
            if case["id"] in results_by_id
        ]

        summary = calculate_summary(ordered_results)

        report = {
            "project": "CloudOps Sentinel",
            "evaluation_type": "RAGAS",
            "evaluation_status": status,
            "completed_cases": len(ordered_results),
            "total_cases": len(test_cases),
            "dataset_name": dataset.get("dataset_name"),
            "dataset_version": dataset.get("version"),
            "model": settings.groq_model,
            "embedding_model": settings.embedding_model,
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "summary": summary,
            "results": ordered_results,
        }

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

        return report

    # Save initial checkpoint.
    save_report("running")

    pending_cases = []

    for case in test_cases:
        case_id = case["id"]
        previous_result = results_by_id.get(case_id)

        if previous_result:
            previous_status = previous_result.get("status")

            scores = previous_result.get("scores", {})
            metric_errors = previous_result.get("metric_errors", {})
            metric_skips = previous_result.get("metric_skips", {})

            metric_names = {
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
            }

            evaluated_metrics = (
                set(scores.keys())
                | set(metric_errors.keys())
                | set(metric_skips.keys())
            )

            all_metrics_accounted_for = (
                metric_names.issubset(evaluated_metrics)
                and not metric_errors
            )

            requires_retrieval = case.get("requires_retrieval", False)

            retrieval_succeeded = (
                previous_result.get("retrieval_status")
                not in {
                    "retrieval_not_attempted",
                    "no_documents_retrieved",
                    "self_rag_failed",
                }
            )

            if (
                previous_status == "completed"
                and all_metrics_accounted_for
                and not is_rate_limit_error(previous_result)
                and (
                    not requires_retrieval
                    or retrieval_succeeded
                )
            ):
                print(f"Skipping completed case: {case_id}")
                continue

        pending_cases.append(case)

    print(f"\nCases remaining: {len(pending_cases)}")

    if not pending_cases:
        report = save_report("completed")
        print("\nAll test cases are already completed.")
        print(f"Report saved to: {report_path}")
        return report

    for index, case in enumerate(pending_cases, start=1):

        case_id = case["id"]

        print(
            f"\n[{index}/{len(pending_cases)}] "
            f"Case: {case_id}"
        )

        try:
            result = await evaluate_case(case, metrics)

        except Exception as error:
            print(f"Unexpected error for {case_id}: {error}")

            result = {
                "id": case_id,
                "question": case.get("question"),
                "status": "failed",
                "error": (
                    f"{type(error).__name__}: {error}"
                ),
                "scores": {},
                "metric_errors": {},
                "metric_skips": {},
                "retrieval_status": "evaluation_failed",
                "latency_seconds": None,
            }

        # Ensure every result has a consistent case ID.
        result["id"] = case_id

        results_by_id[case_id] = result

        if is_rate_limit_error(result):
            report = save_report("paused_rate_limit")

            print("\nGroq rate limit detected.")
            print("Evaluation paused safely.")
            print(f"Checkpoint saved to: {report_path}")

            return report

        # Save after every successfully processed case.
        report = save_report("running")

        print(
            f"Checkpoint saved: "
            f"{len(results_by_id)}/{len(test_cases)} cases"
        )

    report = save_report("completed")

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            report["summary"],
            indent=2,
        )
    )

    print(f"\nReport saved to: {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Run CloudOps Sentinel RAGAS evaluation."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N test cases.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume evaluation from the latest saved report.",
    )

    args = parser.parse_args()

    asyncio.run(
        run_evaluation(
            limit=args.limit,
            resume=args.resume,
        )
    )

if __name__ == "__main__":
    main()
