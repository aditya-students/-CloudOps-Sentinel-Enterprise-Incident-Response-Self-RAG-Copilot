
from langchain_core.documents import Document

import src.self_rag as self_rag


class MockGraph:
    def invoke(self, initial, config):
        retrieved_doc = Document(
            page_content="Payments CPU usage exceeded 85%.",
            metadata={
                "document_name": "payments-high-cpu-runbook.md",
                "source": "payments-high-cpu-runbook.md",
                "source_type": "internal",
            },
        )

        irrelevant_doc = Document(
            page_content="Checkout API readiness probe failed.",
            metadata={
                "document_name": "checkout-api-runbook.md",
                "source": "checkout-api-runbook.md",
                "source_type": "internal",
            },
        )

        return {
            "answer": "Check CPU usage and request patterns.",
            "source_mode": "internal",
            "used_web_search": False,
            "support_status": "fully_supported",
            "usefulness": "useful",
            "relevant_docs": [retrieved_doc],
            "docs": [retrieved_doc, irrelevant_doc],
            "trace": ["Mock evaluation test"],
            "memory": [],
        }


def test_normal_response_excludes_eval_data(monkeypatch):
    monkeypatch.setattr(self_rag, "_graph", MockGraph())

    result = self_rag.run_self_rag(
        question="Why is payments CPU usage high?",
        thread_id="test-normal",
    )

    assert "answer" in result
    assert "sources" in result
    assert "contexts" not in result
    assert "retrieval_contexts" not in result


def test_evaluation_response_includes_contexts(monkeypatch):
    monkeypatch.setattr(self_rag, "_graph", MockGraph())

    result = self_rag.run_self_rag(
        question="Why is payments CPU usage high?",
        thread_id="test-evaluation",
        include_eval_data=True,
    )

    assert len(result["contexts"]) == 1
    assert len(result["retrieval_contexts"]) == 2

    assert "Payments CPU usage" in result["contexts"][0]
    assert "Checkout API readiness" in result["retrieval_contexts"][1]
