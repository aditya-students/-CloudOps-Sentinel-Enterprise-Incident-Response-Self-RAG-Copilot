from pathlib import Path
import shutil

from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.concurrency import run_in_threadpool
import logging

logger = logging.getLogger(__name__)
import time



from src.models import ChatRequest, ChatResponse, UploadResponse
from src.self_rag import run_self_rag
from src.ingestion import ingest_file, namespace, SUPPORTED
from src.db import init_db, save_audit, latest_audits
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)

app = FastAPI(
    title="CloudOps Sentinel — Enterprise Incident Response Self-RAG Copilot",
    version="2.0.0",
    description="Self-RAG copilot for cloud operations, production troubleshooting, and incident-response runbooks.",
)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))

@app.on_event("startup")
def startup():
    init_db()


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )
    
@app.get("/api/health")
def health():
    return {"status": "ok", "service": "cloudops-sentinel-self-rag"}



@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    request_start = time.perf_counter()
    question = payload.question.strip()

    try:
        result = await run_in_threadpool(
            run_self_rag,
            question,
            payload.thread_id.strip(),
        )

        result.setdefault("request_status", "success")
        result.setdefault("http_status", 200)

        await run_in_threadpool(
            save_audit,
            question,
            result,
        )

        return ChatResponse(**result)

    except Exception as e:
        logger.exception("Chat request failed")
        error_text = str(e).lower()

        if "429" in error_text or "rate_limit" in error_text:
            error_category = "rate_limit"
            http_status = 429
        elif "401" in error_text or "403" in error_text:
            error_category = "authentication"
            http_status = 502
        elif "timeout" in error_text:
            error_category = "timeout"
            http_status = 504
        else:
            error_category = "internal_error"
            http_status = 500

        total_latency_ms = (
            time.perf_counter() - request_start
        ) * 1000

        failure_record = {
            "answer": "",
            "route": "Failed",
            "request_status": "failed",
            "http_status": http_status,
            "error_category": error_category,
            "telemetry": {
                "total_latency_ms": round(total_latency_ms, 2),
            },
            "trace": [],
            "sources": [],
        }

        try:
            await run_in_threadpool(
                save_audit,
                question,
                failure_record,
            )
        except Exception:
            # Do not hide the original request failure.
            pass

        raise HTTPException(
            status_code=http_status,
            detail={
                "error": "Request failed",
                "category": error_category,
                "message": (
                    "The language model rate limit has been reached."
                    if error_category == "rate_limit"
                    else "The request could not be completed."
                ),
            },
        )


@app.post("/api/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail="Supported: PDF, TXT, MD, DOCX")
    safe_name = Path(file.filename).name
    target = UPLOADS / safe_name
    with target.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        count = await run_in_threadpool(ingest_file, target)
        return UploadResponse(filename=safe_name, chunks_indexed=count, namespace=namespace())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/audits")
def audits(limit: int = 20):
    return latest_audits(min(max(limit, 1), 100))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)