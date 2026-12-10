
from types import SimpleNamespace
from uuid import uuid4

from src.self_rag import RAGTelemetryCallback


def test_telemetry_callback_records_token_usage():
    callback = RAGTelemetryCallback()
    run_id = uuid4()

    callback.on_chat_model_start(
        serialized={},
        messages=[],
        run_id=run_id,
    )

    message = SimpleNamespace(
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }
    )

    generation = SimpleNamespace(message=message)
    response = SimpleNamespace(
        generations=[[generation]]
    )

    callback.on_llm_end(response, run_id=run_id)

    assert callback.prompt_tokens == 100
    assert callback.completion_tokens == 50
    assert callback.total_tokens == 150
    assert callback.llm_latency_ms >= 0
