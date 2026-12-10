# CloudOps Sentinel V2 — Enterprise Agentic Self-RAG & Incident Response Copilot

An enterprise-style AI incident response copilot built with **LangGraph, FastAPI, Groq, Pinecone and Hugging Face**. CloudOps Sentinel helps cloud operations teams investigate production incidents using private runbooks, evidence-grounded generation, retrieval evaluation, persistent incident memory and observability.

The system implements a Self-RAG workflow that retrieves internal operational knowledge first, evaluates retrieved evidence, rewrites weak queries when needed, and uses external web search as a controlled fallback.

## 🏗️ Architecture

![CloudOps Sentinel Architecture Flowchart](./CloudOps%20Sentinel%20Architecture%20Flowchart.png)

## Application Screenshots

### Incident Response Copilot
![CloudOps Sentinel Dashboard](./Screen1.png)

### Application Interface
![CloudOps Sentinel Interface](./Screen2.png)

V2 extends the original application with a retrieval evaluation framework, RAGAS evaluation, LangSmith tracing, performance telemetry, failure monitoring, an audit dashboard and Docker deployment.

---

## Project Highlights

- **Agentic Self-RAG:** Multi-step retrieval, relevance grading, query rewriting, answer generation and support verification using LangGraph.
- **Private Knowledge Retrieval:** Search operational runbooks and SOPs using Pinecone vector search.
- **Persistent Incident Memory:** Maintain conversation context using LangGraph SQLite checkpointing.
- **Evaluation Framework:** Evaluate retrieval quality across 20 operational test cases.
- **RAGAS Evaluation:** Measure Faithfulness, Answer Relevancy, Context Precision and Context Recall.
- **LangSmith Observability:** Trace LangGraph executions and inspect workflow nodes.
- **Performance Telemetry:** Capture request latency, retrieval latency, LLM latency and token usage.
- **Failure Monitoring:** Track HTTP status codes, request failures, authentication errors and rate limits.
- **Audit Trail Dashboard:** Inspect request history and operational metrics.
- **Docker Deployment:** Containerized application with CPU-only PyTorch installation.

---

## Architecture

```text
                   USER INCIDENT / FOLLOW-UP
                              |
                              v
                    FASTAPI APPLICATION
                              |
                              v
                   LANGGRAPH SELF-RAG
                              |
                              v
                   SQLITE MEMORY CHECKPOINT
                              |
                              v
                    CONTEXTUALIZE QUESTION
                              |
                              v
                      DECIDE RETRIEVAL
                              |
                 +------------+------------+
                 |                         |
                 v                         v
          PRIVATE RETRIEVAL           DIRECT ANSWER
                 |                    GENERAL KNOWLEDGE
                 v
           PINECONE VECTOR DB
                 |
                 v
          GRADE RETRIEVED DOCUMENTS
                 |
          +------+------+
          |             |
          v             v
       RELEVANT      WEAK / MISSING
          |             |
          v             v
       GENERATE     REWRITE QUERY
          |             |
          v             v
        IsSUP       RETRY RETRIEVAL
          |             |
          v             v
       IsUSE       WEB SEARCH FALLBACK
          |             |
          +------+------+
                 |
                 v
            FINAL ANSWER
                 |
                 v
          SQLITE AUDIT TRAIL
                 |
                 v
        TELEMETRY + LANGSMITH
```

### Self-RAG workflow

1. Contextualize the user's question using previous incident conversation history.
2. Decide whether internal retrieval is required.
3. Retrieve relevant document chunks from Pinecone.
4. Grade retrieved documents for relevance.
5. Rewrite the retrieval query when the evidence is insufficient.
6. Use controlled internet search when private knowledge remains insufficient.
7. Generate an answer using the available evidence.
8. Verify answer support and usefulness.
9. Revise or return an appropriate response.
10. Save conversation state and request audit information.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Agentic Orchestration | LangGraph |
| LLM | Groq — `openai/gpt-oss-120b` |
| LLM Framework | LangChain |
| Embeddings | Hugging Face — `all-MiniLM-L6-v2` |
| Vector Database | Pinecone |
| Web Search | Tavily |
| Persistent Memory | SQLite / LangGraph Checkpointer |
| Evaluation | RAGAS |
| Tracing | LangSmith |
| Frontend | HTML, CSS, JavaScript |
| Containerization | Docker |
| Testing | Pytest |

---

## Application Features

### 1. Incident Response Copilot

The incident chat interface allows engineers to ask operational questions and receive actionable troubleshooting guidance based on available runbooks.

Example:

> Our checkout API is returning 502 errors after deployment. What should the on-call engineer check first?

The system retrieves relevant internal documentation and generates an answer grounded in the available evidence.

### 2. Runbook Vault

Upload operational knowledge directly through the application.

Supported document formats:

- PDF
- TXT
- Markdown
- DOCX

The ingestion pipeline loads documents, splits them into chunks, generates embeddings and stores them in the configured Pinecone namespace.

### 3. Persistent Incident Memory

Every browser incident session has a persistent `thread_id`.

LangGraph SQLite checkpointing stores conversation state in:

```text
data/langgraph_memory.sqlite
```

Example:

**Question 1**

> Our checkout API is returning 502 errors after deployment. What should I check first?

**Question 2**

> What should I check next if that doesn't work?

The contextualization node uses the previous incident context to understand the follow-up question.

### 4. Controlled Web Search Fallback

Private knowledge is preferred. External search is used when internal evidence is insufficient.

The system distinguishes private operational evidence from external guidance.

### 5. Audit Trail

The Audit Trail dashboard provides:

- Total requests
- Successful and failed requests
- Average request latency
- Rate-limit counts
- Individual request records
- HTTP status codes
- Token usage and available telemetry

---

## V2 — Evaluation & Observability

### 1. Retrieval Evaluation Framework

A custom evaluation framework was implemented to measure retrieval quality against a 20-case operational test dataset.

Dataset:

```text
evaluation/datasets/cloudops_test_dataset.json
```

The dataset contains test cases CO001–CO020, including expected routes, documents, concepts and ground-truth answers.

Implemented metrics:

| Metric | Purpose |
|---|---|
| Precision@K | Measures the proportion of retrieved results that are relevant. |
| Recall@K | Measures how many relevant documents were retrieved. |
| MRR | Measures the rank of the first relevant result. |
| Hit Rate@K | Measures whether at least one relevant result was retrieved. |
| Routing Accuracy | Measures correctness of retrieval routing decisions. |
| Retrieval Latency | Measures retrieval execution time. |

**Initial retrieval benchmark**

The first benchmark was conducted against the initial three-runbook knowledge base.

| Metric | Result |
|---|---:|
| Precision@3 | 0.35 |
| Recall@3 | 1.00 |
| MRR | 0.975 |
| Hit Rate@3 | 1.00 |
| Average Retrieval Latency | 4,289.61 ms |

These results represent an initial small knowledge-base benchmark, not enterprise-scale performance.

### 2. RAGAS Evaluation

RAGAS is integrated to evaluate generated responses and retrieved evidence.

Implemented metrics:

- **Faithfulness:** Measures whether the generated answer is supported by retrieved evidence.
- **Answer Relevancy:** Measures how relevant the answer is to the user's question.
- **Context Precision:** Measures the relevance and ranking quality of retrieved contexts.
- **Context Recall:** Measures whether the retrieved contexts contain the information needed to answer the question.

Evaluation runner:

```bash
python -m evaluation.run_ragas
```

Resume an interrupted evaluation:

```bash
python -m evaluation.run_ragas --resume
```

Evaluation results are incrementally saved in:

```text
evaluation/results/
```

The runner supports checkpointing, retrying failed cases and pausing safely when API rate limits are encountered.

**Evaluation status:** The 20-case RAGAS evaluation is partially complete. Eight cases have all four metric scores, one case has partial scores, and the remaining cases require evaluation. Groq token-per-day limits interrupted execution. The results are retained in the JSON checkpoint files.

No full-dataset RAGAS average is claimed.

### 3. LangSmith Tracing

LangSmith integration provides visibility into LangGraph execution.

It helps inspect:

- Graph execution and individual nodes
- Retrieval and query rewriting
- LLM execution
- Run metadata and tags
- Workflow failures
- Execution traces

Configure the following environment variables:

```env
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=CLOUD_OPS_Project
```

Tracing is optional and can be disabled by setting `LANGSMITH_TRACING=false`.

### 4. Performance & Cost Observability

Each chat response can expose:

| Telemetry | Description |
|---|---|
| Total Latency | Overall request execution time |
| Retrieval Latency | Time spent retrieving internal documents |
| LLM Latency | Measured LLM execution time |
| Prompt Tokens | Tokens sent to the model |
| Completion Tokens | Tokens generated by the model |
| Total Tokens | Combined prompt and completion tokens |
| Estimated Cost | Optional cost field |

Telemetry is returned by the API and persisted in the SQLite audit database.

Estimated cost is currently unconfigured because verified model pricing has not yet been added.

### 5. Failure Observability

The application records request outcomes, including:

- Successful requests
- Failed requests
- HTTP status codes
- Rate-limit errors
- Authentication failures
- Timeout errors
- Internal application errors

Failure records are retained in the audit database, allowing the dashboard to display both successful and unsuccessful requests.

---

## Project Structure

```text
CloudOps-Sentinel/
│
├── app.py
├── data_ingestion.py
│
├── src/
│   ├── config.py
│   ├── db.py
│   ├── ingestion.py
│   ├── models.py
│   ├── self_rag.py
│   └── vectorstore.py
│
├── documents/
│   ├── checkout-api-runbook.md
│   ├── payments-high-cpu-runbook.md
│   └── deployment-rollback-sop.md
│
├── evaluation/
│   ├── datasets/
│   │   └── cloudops_test_dataset.json
│   ├── results/
│   ├── metrics.py
│   ├── evaluator.py
│   ├── run_benchmark.py
│   └── run_ragas.py
│
├── tests/
│   ├── test_metrics.py
│   ├── test_evaluator.py
│   ├── test_self_rag.py
│   └── test_telemetry.py
│
├── templates/
│   └── index.html
│
├── static/
│   ├── styles.css
│   └── app.js
│
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

Runtime directories such as `data/` and `uploads/` are created by the application when required and are excluded from version control.

---

## Installation & Setup

### Prerequisites

- Python 3.11 or later
- Git
- Docker (optional)
- Groq API key
- Pinecone API key
- Tavily API key (for external search fallback)
- LangSmith API key (optional)

### 1. Clone the repository

```bash
git clone https://github.com/aditya-students/-CloudOps-Sentinel-Enterprise-Incident-Response-Self-RAG-Copilot.git

cd -CloudOps-Sentinel-Enterprise-Incident-Response-Self-RAG-Copilot
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

For the application:

```bash
python -m pip install -r requirements.txt
```

For development, testing and evaluation:

```bash
python -m pip install -r requirements-dev.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Configure the required API keys:

```env
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-120b

PINECONE_API_KEY=
PINECONE_INDEX_NAME=cloudops-sentinel-groq-self-rag
PINECONE_NAMESPACE=incident-runbooks
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

TAVILY_API_KEY=

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

TOP_K=5

DATABASE_PATH=data/audit.db

LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=CLOUD_OPS_Project
```

Refer to `.env.example` for the complete configuration options.

**Security:** Never commit `.env` or expose API credentials in source code, screenshots or logs.

### 5. Build the Pinecone knowledge base

Place initial operational documents inside `documents/`.

Run:

```bash
python data_ingestion.py
```

The ingestion pipeline:

1. Loads documents.
2. Splits documents into chunks.
3. Generates Hugging Face embeddings.
4. Creates or validates the configured Pinecone index.
5. Upserts vectors into the configured namespace.

The application and ingestion pipeline share the same embedding configuration, index and namespace.

---

## Running the Application

Start the FastAPI application:

```bash
python app.py
```

Alternatively:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

### API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Application dashboard |
| `/api/health` | GET | Health check |
| `/api/chat` | POST | Incident chat |
| `/api/upload` | POST | Upload operational documents |
| `/api/audits` | GET | Retrieve audit records |

---

## Docker Deployment

The application is containerized using Docker.

The Docker image uses:

- Python 3.11 slim base image
- CPU-only PyTorch for Hugging Face embeddings
- BuildKit pip caching for faster rebuilds
- Persistent Docker volumes for runtime data and uploads
- Uvicorn as the application server

### Pull the published image

```bash
docker pull adityabhosale45/cloudops-sentinel:v2
```

Docker Hub:

https://hub.docker.com/r/adityabhosale45/cloudops-sentinel

### Run the container

Create a `.env` file with the required application credentials, then run:

```bash
docker run -d \
  --name cloudops-sentinel \
  -p 8000:8080 \
  --env-file .env \
  -v cloudops-data:/app/data \
  -v cloudops-uploads:/app/uploads \
  adityabhosale45/cloudops-sentinel:v2
```

For PowerShell:

```powershell
docker run -d `
  --name cloudops-sentinel `
  -p 8000:8080 `
  --env-file .env `
  -v cloudops-data:/app/data `
  -v cloudops-uploads:/app/uploads `
  adityabhosale45/cloudops-sentinel:v2
```

Open:

```text
http://localhost:8000
```

Check container status:

```bash
docker ps
```

View application logs:

```bash
docker logs -f cloudops-sentinel
```

Health check:

```text
http://localhost:8000/api/health
```

---

## Running Tests & Benchmarks

### Automated test suite

```bash
python -m pytest -q
```

The current regression suite contains 18 passing tests.

### Retrieval benchmark

```bash
python -m evaluation.run_benchmark
```

### RAGAS evaluation

```bash
python -m evaluation.run_ragas
```

Resume an existing checkpoint:

```bash
python -m evaluation.run_ragas --resume
```

Evaluation outputs are stored in `evaluation/results/`.

---

## Current Limitations

- The initial retrieval benchmark uses a small knowledge base containing three runbooks. Its results should not be treated as enterprise-scale performance.
- Full 20-case RAGAS evaluation remains incomplete because of Groq API token quotas.
- Estimated monetary cost is not configured.
- SQLite is used for local persistence and audit storage. A production deployment would benefit from a managed database and production-grade checkpoint storage.
- Production authentication, role-based access control, multi-user isolation, and deployment hardening would be necessary before handling real production incidents.

---

## Future Improvements

- Complete the full 20-case RAGAS evaluation.
- Expand the runbook dataset and benchmark against larger knowledge bases.
- Add verified model pricing and cost-per-request analytics.
- Add role-based access control and authentication.
- Introduce PostgreSQL-based production persistence.
- Add distributed tracing and additional infrastructure monitoring.
- Deploy to a cloud environment with CI/CD and automated health monitoring.

---

## Author

**Aditya Bhosale**

BE Computer Engineering — Artificial Intelligence & Machine Learning

GitHub: https://github.com/aditya-students

---

*CloudOps Sentinel V2 — Building evidence-grounded AI systems for enterprise cloud operations and incident response.*
