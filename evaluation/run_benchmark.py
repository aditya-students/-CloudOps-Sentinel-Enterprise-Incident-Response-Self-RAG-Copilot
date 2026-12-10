
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluation.evaluator import load_dataset
from evaluation.metrics import calculate_retrieval_metrics
from src.vectorstore import retrieve_with_scores


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def deduplicate_documents(retrieved_chunks):
    """
    Keep the highest-ranked occurrence of each document.
    Pinecone results are ordered by retrieval score.
    """
    unique_documents = []
    seen = set()

    for item in retrieved_chunks:
        name = item["document_name"]

        if name not in seen:
            seen.add(name)
            unique_documents.append(item)

    return unique_documents


def run_benchmark(document_k=3, chunk_k=15):
    """
    Run retrieval evaluation against the live Pinecone index.

    chunk_k:
        Number of chunks retrieved from Pinecone.

    document_k:
        Maximum number of unique documents used for evaluation.
    """

    if document_k <= 0 or chunk_k <= 0:
        raise ValueError("document_k and chunk_k must be greater than zero.")

    if document_k > chunk_k:
        raise ValueError("document_k cannot exceed chunk_k.")

    dataset = load_dataset()

    test_cases = [
        case for case in dataset
        if case.get("requires_retrieval", False)
    ]

    if not test_cases:
        raise ValueError("No retrieval test cases found in the dataset.")

    results = []
    errors = []

    print("\nCloudOps Sentinel Retrieval Benchmark")
    print(f"Total retrieval test cases: {len(test_cases)}")
    print(f"Chunk retrieval K: {chunk_k}")
    print(f"Document-level K: {document_k}\n")

    for index, case in enumerate(test_cases, start=1):

        print(f"[{index}/{len(test_cases)}] Evaluating {case['id']}")

        start_time = time.perf_counter()

        try:
            # Step 1: Retrieve chunks from Pinecone
            retrieved_chunks = retrieve_with_scores(
                query=case["question"],
                k=chunk_k,
            )

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            # Step 2: Deduplicate chunks into unique documents
            unique_results = deduplicate_documents(retrieved_chunks)

            # Step 3: Keep only the top document_k unique documents
            unique_results = unique_results[:document_k]

            retrieved_documents = [
                item["document_name"]
                for item in unique_results
            ]

            # Step 4: Calculate retrieval metrics
            metrics = calculate_retrieval_metrics(
                retrieved_docs=retrieved_documents,
                relevant_docs=case["expected_documents"],
                k=document_k,
            )

            # Step 5: Store individual case results
            result = {
                "id": case["id"],
                "category": case.get("category", "unknown"),
                "question": case["question"],
                "expected_documents": case["expected_documents"],
                "retrieved_documents": retrieved_documents,
                "retrieval_scores": unique_results,
                "retrieval_latency_ms": round(latency_ms, 2),
                **metrics,
            }

            results.append(result)

            print(f"  Retrieved: {retrieved_documents}")
            print(
                f"  Precision@{document_k}: "
                f"{metrics['precision_at_k']}"
            )
            print(
                f"  Recall@{document_k}: "
                f"{metrics['recall_at_k']}"
            )
            print(
                f"  MRR: {metrics['mrr']}"
            )
            print(
                f"  Hit Rate@{document_k}: "
                f"{metrics['hit_rate_at_k']}"
            )
            print(f"  Latency: {latency_ms:.2f} ms")

        except Exception as exc:

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            errors.append({
                "id": case["id"],
                "error": str(exc),
                "latency_ms": round(latency_ms, 2),
            })

            print(f"  ERROR: {exc}")

    if not results:
        raise RuntimeError(
            "All retrieval test cases failed. "
            "No benchmark report generated."
        )

    # Step 6: Calculate aggregate metrics
    metric_names = [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "hit_rate_at_k",
    ]

    aggregate_metrics = {
        metric: round(
            sum(result[metric] for result in results)
            / len(results),
            4,
        )
        for metric in metric_names
    }

    average_latency = round(
        sum(
            result["retrieval_latency_ms"]
            for result in results
        ) / len(results),
        2,
    )

    # Step 7: Build benchmark report
    report = {
        "benchmark_name": "CloudOps Sentinel Retrieval Benchmark",
        "generated_at": datetime.now(timezone.utc).isoformat(),

        "dataset_total_cases": len(dataset),
        "retrieval_test_cases": len(test_cases),

        "successful_cases": len(results),
        "failed_cases": len(errors),

        "chunk_retrieval_k": chunk_k,
        "document_level_k": document_k,

        "aggregate_metrics": aggregate_metrics,

        "average_retrieval_latency_ms": average_latency,

        "results": results,
        "errors": errors,

        "notes": [
            "Metrics are calculated at the unique-document level.",
            "Retrieved chunks are deduplicated by document name.",
            "The highest-ranked occurrence of each document is retained.",
            "Retrieval scores are raw Pinecone scores, not probabilities.",
            "Routing accuracy and answer quality are not evaluated here.",
            "Latency includes embedding and Pinecone retrieval time.",
        ],
    }

    # Step 8: Save JSON report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        RESULTS_DIR / f"retrieval_benchmark_{timestamp}.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Step 9: Print final summary
    print("\n========== BENCHMARK SUMMARY ==========")

    print(
        f"Successful cases: "
        f"{len(results)}/{len(test_cases)}"
    )

    print(f"Failed cases: {len(errors)}")

    for metric, value in aggregate_metrics.items():
        print(f"{metric}: {value}")

    print(
        f"Average retrieval latency: "
        f"{average_latency} ms"
    )

    print(f"\nReport saved to: {output_path}")

    return report


if __name__ == "__main__":
    run_benchmark(
        document_k=3,
        chunk_k=15,
    )
