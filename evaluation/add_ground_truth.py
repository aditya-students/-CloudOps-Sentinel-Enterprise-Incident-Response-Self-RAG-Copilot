
import json
from pathlib import Path

DATASET_PATH = Path("evaluation/datasets/cloudops_test_dataset.json")

GROUND_TRUTH = {
    "CO001": (
        "Compare the incident start time with the latest deployment timestamp. "
        "Check checkout-api deployment and pod status, inspect readiness-probe "
        "failures, review application logs, verify environment variables and "
        "secrets, and check connectivity to the Payment Gateway and Orders database."
    ),
    "CO002": (
        "Inspect readiness-probe failures and checkout-api pod health. "
        "A pod that fails readiness checks must not receive production traffic. "
        "Review application logs and relevant Kubernetes events."
    ),
    "CO003": (
        "The Checkout API communicates with the Payment Gateway, Inventory Service, "
        "Redis session cache, and PostgreSQL Orders database."
    ),
    "CO004": (
        "Rollback is appropriate when the new release is strongly correlated "
        "with the incident and the error rate remains above 5% for five minutes. "
        "Use the approved deployment rollback procedure to restore the last "
        "known healthy image."
    ),
    "CO005": (
        "Verify connectivity from checkout-api to the Payment Gateway. "
        "Review application logs for dependency or configuration errors and "
        "verify that required environment variables and secrets are present."
    ),
    "CO006": (
        "Escalate to the database team when connection-pool errors continue "
        "after application rollback."
    ),
    "CO007": (
        "Start the high CPU procedure when average payments service CPU "
        "utilization remains above 85% for 10 minutes, or when latency rises "
        "together with CPU saturation."
    ),
    "CO008": (
        "Compare CPU usage across payments replicas. One hot replica can indicate "
        "a stuck worker or uneven traffic distribution."
    ),
    "CO009": (
        "Check application latency, request rate, error rate, and queue depth "
        "before scaling the payments service."
    ),
    "CO010": (
        "Unusually high CPU usage can be caused by retry storms, timeout loops, "
        "serialization errors, or unusually expensive requests. Review application "
        "logs and recent deployments or feature-flag changes."
    ),
    "CO011": (
        "Scale payments replicas when the service is healthy but available "
        "capacity is insufficient. Follow the approved production autoscaling limit."
    ),
    "CO012": (
        "Do not disable CPU limits or remove production resource controls during "
        "an incident without platform-team approval."
    ),
    "CO013": (
        "Before rollback, confirm the currently deployed image/version and the "
        "last known healthy version. Capture relevant application logs, "
        "Kubernetes events, and dashboard screenshots. Announce the rollback "
        "in the incident channel."
    ),
    "CO014": (
        "Before rolling back application code, verify that database migrations "
        "are backward-compatible."
    ),
    "CO015": (
        "After rollback, keep the incident open until metrics remain stable "
        "for 15 minutes. Verify readiness, error rate, latency, and at least "
        "one business-level health check."
    ),
    "CO016": (
        "Use the deployment platform's approved rollback action to restore "
        "the last known healthy application image. Do not manually edit "
        "production containers."
    ),
    "CO017": (
        "Announce the rollback in the incident channel before initiating it."
    ),
    "CO018": (
        "A rollback is appropriate when a newly deployed version is strongly "
        "correlated with a customer-impacting regression and recovery through "
        "a safe configuration change is not faster."
    ),
    "CO019": (
        "After restoring the last known healthy application image, verify "
        "readiness, error rate, latency, and at least one business-level "
        "health check. Keep the incident open until metrics remain stable "
        "for 15 minutes."
    ),
    "CO020": (
        "When high CPU begins directly after a deployment and customer impact "
        "is increasing, use the approved rollback procedure rather than "
        "continuing to scale a faulty release. Restore the last known healthy "
        "application image and verify readiness, error rate, latency, and "
        "business-level health."
    ),
}


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    test_cases = dataset.get("test_cases")

    if not isinstance(test_cases, list):
        raise ValueError("Dataset does not contain a valid test_cases list.")

    case_ids = {case.get("id") for case in test_cases}
    missing = set(GROUND_TRUTH) - case_ids

    if missing:
        raise ValueError(f"Missing test case IDs: {sorted(missing)}")

    backup_path = DATASET_PATH.with_suffix(".json.bak")
    backup_path.write_text(
        DATASET_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    for case in test_cases:
        case_id = case["id"]
        case["ground_truth"] = GROUND_TRUTH[case_id]

    dataset["version"] = "1.1"

    with DATASET_PATH.open("w", encoding="utf-8") as file:
        json.dump(dataset, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"Updated {len(test_cases)} test cases.")
    print(f"Dataset version: {dataset['version']}")
    print(f"Backup created: {backup_path}")
    print("Ground-truth coverage:", len(GROUND_TRUTH), "/", len(test_cases))


if __name__ == "__main__":
    main()
