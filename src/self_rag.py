
from typing import List, TypedDict, Literal, Annotated
import operator
import sqlite3
from pathlib import Path
import time
from contextvars import ContextVar
from langchain_core.callbacks import BaseCallbackHandler

from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from tavily import TavilyClient

from src.config import get_settings
from src.vectorstore import get_retriever


class RAGState(TypedDict, total=False):
    user_question: str
    question: str
    memory: Annotated[List[str], operator.add]
    retrieval_query: str
    web_query: str
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str
    support_status: Literal[
        "fully_supported", "partially_supported", "no_support", ""
    ]
    evidence: List[str]
    usefulness: Literal["useful", "not_useful", ""]
    use_reason: str
    support_retries: int
    retrieval_rewrites: int
    web_rewrites: int
    source_mode: Literal["internal", "web", "direct", "none"]
    used_web_search: bool
    trace: List[str]
    retrieval_latency_ms: float


class RetrieveDecision(BaseModel):
    should_retrieve: bool


class RelevanceDecision(BaseModel):
    is_relevant: bool


class SupportDecision(BaseModel):
    status: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)


class UsefulnessDecision(BaseModel):
    status: Literal["useful", "not_useful"]
    reason: str


class QueryRewrite(BaseModel):
    query: str


class RAGTelemetryCallback(BaseCallbackHandler):
    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.llm_latency_ms = 0.0
        self._start_times = {}

    def on_llm_start(self, serialized, prompts, run_id, **kwargs):
        self._start_times[str(run_id)] = time.perf_counter()

    def on_chat_model_start(
        self, serialized, messages, run_id, **kwargs
    ):
        self._start_times[str(run_id)] = time.perf_counter()

    def on_llm_end(self, response, run_id, **kwargs):
        start = self._start_times.pop(str(run_id), None)

        if start is not None:
            self.llm_latency_ms += (
                time.perf_counter() - start
            ) * 1000

        for generation in response.generations:
            for item in generation:
                message = getattr(item, "message", None)

                if not message:
                    continue

                usage = getattr(message, "usage_metadata", None) or {}

                self.prompt_tokens += usage.get("input_tokens", 0)
                self.completion_tokens += usage.get("output_tokens", 0)
                self.total_tokens += usage.get(
                    "total_tokens",
                    usage.get("input_tokens", 0)
                    + usage.get("output_tokens", 0),
                )

    def on_llm_error(self, error, run_id, **kwargs):
        start = self._start_times.pop(str(run_id), None)

        if start is not None:
            self.llm_latency_ms += (
                time.perf_counter() - start
            ) * 1000


def _llm():
    s = get_settings()

    if not s.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not configured")

    return ChatGroq(
        api_key=s.groq_api_key,
        model=s.groq_model,
        temperature=0,
    )


def _trace(state: RAGState, item: str):
    return [*(state.get("trace") or []), item]


def _format_context(docs: List[Document]) -> str:
    blocks = []

    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}

        if meta.get("source_type") == "web":
            head = (
                f"[WEB {i}] "
                f"{meta.get('title', '')} | {meta.get('url', '')}"
            )
        else:
            head = (
                f"[INTERNAL {i}] "
                f"{meta.get('title') or meta.get('document_name') or meta.get('source', '')}"
            )

            if meta.get("page") is not None:
                head += f" | page {int(meta['page']) + 1}"

        blocks.append(f"{head}\n{d.page_content}")

    return "\n\n---\n\n".join(blocks)


def _memory_text(state: RAGState, limit: int = 4) -> str:
    items = state.get("memory") or []

    return (
        "\n\n".join(items[-limit:])
        if items
        else "No previous conversation context."
    )


def contextualize_question(state: RAGState):
    history = _memory_text(state)
    user_question = state.get("user_question") or state.get("question", "")

    if not state.get("memory"):
        return {
            "question": user_question,
            "trace": _trace(state, "Memory: new incident session"),
        }

    parser = PydanticOutputParser(pydantic_object=QueryRewrite)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the newest user message as a standalone cloud-operations "
            "question using the previous conversation only when needed. "
            "Preserve service names, symptoms, errors, and constraints. "
            "If the message already stands alone, return it unchanged. "
            "Do not answer the question.\n\n{format_instructions}",
        ),
        (
            "human",
            "Previous conversation:\n{history}\n\nNewest message:\n{question}",
        ),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser

    out = chain.invoke({
        "history": history,
        "question": user_question,
    })

    return {
        "question": out.query,
        "trace": _trace(
            state,
            f"Memory contextualized question: {out.query}",
        ),
    }


def commit_memory(state: RAGState):
    user_question = state.get("user_question") or state.get("question", "")
    answer = state.get("answer", "")
    route = state.get("source_mode", "none")

    entry = f"User: {user_question}\nAssistant ({route}): {answer}"

    return {
        "memory": [entry],
        "trace": _trace(state, "SQLite memory checkpoint updated"),
    }



def decide_retrieval(state: RAGState):
    question = state.get("question", "")
    question_lower = question.lower()

    # Deterministic safeguard for operational questions.
    operational_keywords = (
        "checkout-api",
        "checkout api",
        "runbook",
        "production incident",
        "incident response",
        "readiness probe",
        "readiness-probe",
        "readiness probes",
        "502",
        "on-call",
        "rollback",
        "deployment",
        "failing pods",
        "pod failure",
        "service error",
        "payment gateway",
        "high cpu",
        "payments",
        "replicas",
        "uneven traffic",
        "traffic distribution",
        "queue depth",
        "scaling the payments service",
    )

    matched_keywords = [
        keyword
        for keyword in operational_keywords
        if keyword in question_lower
    ]

    if matched_keywords:
        return {
            "need_retrieval": True,
            "trace": _trace(
                state,
                "Retrieval decision: True "
                f"(operational safeguard: {', '.join(matched_keywords)})",
            ),
        }

    # Use the existing LLM decision for other questions.
    parser = PydanticOutputParser(
        pydantic_object=RetrieveDecision
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You decide whether the question needs retrieval. "
            "Choose true for cloud operations, production incidents, "
            "service runbooks, deployment procedures, infrastructure "
            "behavior, troubleshooting steps, specific/current technical "
            "facts, or whenever evidence is needed. Choose false only for "
            "generic technical explanations that can safely be answered "
            "from general knowledge. If unsure choose true.\n\n"
            "{format_instructions}",
        ),
        ("human", "Question: {question}"),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser
    out = chain.invoke({"question": question})

    return {
        "need_retrieval": out.should_retrieve,
        "trace": _trace(
            state,
            f"Retrieval decision: {out.should_retrieve}",
        ),
    }

    parser = PydanticOutputParser(pydantic_object=RetrieveDecision)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You decide whether the question needs retrieval. "
            "Choose true for cloud operations, production incidents, "
            "service runbooks, deployment procedures, infrastructure "
            "behavior, troubleshooting steps, specific/current technical "
            "facts, or whenever evidence is needed. Choose false only for "
            "generic technical explanations that can safely be answered "
            "from general knowledge. If unsure choose true.\n\n"
            "{format_instructions}",
        ),
        ("human", "Question: {question}"),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser
    out = chain.invoke({"question": state["question"]})

    return {
        "need_retrieval": out.should_retrieve,
        "trace": _trace(
            state,
            f"Retrieval decision: {out.should_retrieve}",
        ),
    }


def route_after_decide(state: RAGState) -> Literal["direct", "retrieve"]:
    return "retrieve" if state.get("need_retrieval", True) else "direct"


def generate_direct(state: RAGState):
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer briefly from general technical knowledge only. "
            "Do not invent organization-specific infrastructure, "
            "runbooks, credentials, incident history, or deployment procedures.",
        ),
        ("human", "{question}"),
    ])

    ans = _llm().invoke(
        prompt.format_messages(question=state["question"])
    ).content

    return {
        "answer": ans,
        "source_mode": "direct",
        "trace": _trace(state, "Generated direct answer"),
    }



def retrieve_internal(state: RAGState):
    q = state.get("retrieval_query") or state["question"]

    retrieval_start = time.perf_counter()
    docs = get_retriever().invoke(q)
    retrieval_latency_ms = (
        time.perf_counter() - retrieval_start
    ) * 1000

    for d in docs:
        d.metadata = {
            **(d.metadata or {}),
            "source_type": "internal",
        }

    return {
        "docs": docs,
        "relevant_docs": [],
        "source_mode": "internal",
        "retrieval_latency_ms": retrieval_latency_ms,
        "trace": _trace(
            state,
            f"Internal retrieval: {len(docs)} chunks "
            f"({retrieval_latency_ms:.2f} ms)",
        ),
    }


def grade_relevance(state: RAGState):
    parser = PydanticOutputParser(
        pydantic_object=RelevanceDecision
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are a strict document relevance evaluator for an enterprise
CloudOps incident-response RAG system.

Determine whether the supplied document contains evidence that is
directly useful for answering the user's specific question.

Follow these rules carefully:

1. SERVICE MATCH:
   If the question names a specific service, prioritize documents
   concerning that service.

2. REJECT UNRELATED SERVICES:
   A document about another service is irrelevant merely because
   it mentions similar technical concepts such as deployments,
   CPU, errors, scaling, or rollback.

3. TOPIC MATCH:
   The document must address the actual problem, symptom,
   dependency, procedure, or operational question being asked.

4. SHARED PROCEDURES:
   A general SOP can be relevant when its instructions directly
   apply to the requested operation.

5. PARTIAL EVIDENCE:
   A document does not need to contain the complete answer.
   Mark it relevant if it contains meaningful evidence that
   directly contributes to answering the question.

6. STRICT FILTERING:
   Do not mark a document relevant simply because it contains
   keywords that overlap with the question.

Examples:

Question: Checkout API returning 502 errors after deployment.
Document: Payments service high CPU troubleshooting.
Decision: irrelevant.

Question: Checkout API returning 502 errors after deployment.
Document: Checkout API production runbook covering 502 errors.
Decision: relevant.

Question: How should a production application be rolled back?
Document: Production Deployment Rollback SOP.
Decision: relevant.

Return your decision using the required output format.

{format_instructions}
            """,
        ),
        (
            "human",
            """
Question:
{question}

Document name:
{document_name}

Document content:
{document}
            """,
        ),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser

    relevant = []

    for document in state.get("docs", []):
        metadata = document.metadata or {}

        document_name = (
            metadata.get("document_name")
            or metadata.get("title")
            or metadata.get("source")
            or "unknown"
        )

        try:
            decision = chain.invoke({
                "question": state["question"],
                "document_name": str(document_name),
                "document": document.page_content[:7000],
            })

            if decision.is_relevant:
                relevant.append(document)

        except Exception:
            continue

    mode = state.get("source_mode", "internal")

    return {
        "relevant_docs": relevant,
        "trace": _trace(
            state,
            f"Relevance grade ({mode}): "
            f"{len(relevant)}/{len(state.get('docs', []))} relevant",
        ),
    }

    parser = PydanticOutputParser(pydantic_object=RelevanceDecision)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Judge relevance at the topic/evidence level. "
            "A document is relevant when it contains information useful "
            "for answering the user's question. Do not require the exact "
            "final answer. Be strict about unrelated content.\n\n"
            "{format_instructions}",
        ),
        (
            "human",
            "Question:\n{question}\n\nDocument:\n{document}",
        ),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser
    relevant = []

    for d in state.get("docs", []):
        try:
            decision = chain.invoke({
                "question": state["question"],
                "document": d.page_content[:7000],
            })

            if decision.is_relevant:
                relevant.append(d)

        except Exception:
            continue

    mode = state.get("source_mode", "internal")

    return {
        "relevant_docs": relevant,
        "trace": _trace(
            state,
            f"Relevance grade ({mode}): "
            f"{len(relevant)}/{len(state.get('docs', []))} relevant",
        ),
    }


def route_after_relevance(
    state: RAGState,
) -> Literal["generate", "rewrite_internal", "rewrite_web", "no_answer"]:

    if state.get("relevant_docs"):
        return "generate"

    s = get_settings()

    if state.get("source_mode") == "web":
        if state.get("web_rewrites", 0) < s.max_web_rewrites:
            return "rewrite_web"

        return "no_answer"

    if state.get("retrieval_rewrites", 0) < s.max_retrieval_rewrites:
        return "rewrite_internal"

    return "rewrite_web"


def rewrite_internal_query(state: RAGState):
    parser = PydanticOutputParser(pydantic_object=QueryRewrite)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the operations question for semantic vector retrieval "
            "over internal cloud runbooks, SOPs, postmortems, architecture "
            "notes, and troubleshooting documents. Use 6-18 words, preserve "
            "service names and error symptoms, add useful operations "
            "keywords, remove filler, and do not answer.\n\n"
            "{format_instructions}",
        ),
        (
            "human",
            "Question: {question}\nPrevious query: {previous}",
        ),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser

    out = chain.invoke({
        "question": state["question"],
        "previous": state.get("retrieval_query", ""),
    })

    return {
        "retrieval_query": out.query,
        "retrieval_rewrites": state.get("retrieval_rewrites", 0) + 1,
        "docs": [],
        "relevant_docs": [],
        "trace": _trace(
            state,
            f"Rewrote internal query: {out.query}",
        ),
    }


def rewrite_web_query(state: RAGState):
    parser = PydanticOutputParser(pydantic_object=QueryRewrite)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the question into a concise internet search query "
            "of 6-14 words. Preserve important entities. Add recency "
            "wording when the question asks for latest/current/today. "
            "Do not answer.\n\n{format_instructions}",
        ),
        (
            "human",
            "Question: {question}\nPrevious web query: {previous}",
        ),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser

    out = chain.invoke({
        "question": state["question"],
        "previous": state.get("web_query", ""),
    })

    return {
        "web_query": out.query,
        "web_rewrites": state.get("web_rewrites", 0) + 1,
        "docs": [],
        "relevant_docs": [],
        "trace": _trace(
            state,
            f"Prepared internet search query: {out.query}",
        ),
    }


def web_search(state: RAGState):
    s = get_settings()

    if not s.tavily_api_key:
        return {
            "docs": [],
            "source_mode": "web",
            "used_web_search": True,
            "trace": _trace(
                state,
                "Internet search unavailable: TAVILY_API_KEY missing",
            ),
        }

    client = TavilyClient(api_key=s.tavily_api_key)
    q = state.get("web_query") or state["question"]

    response = client.search(
        query=q,
        search_depth="advanced",
        max_results=5,
        include_answer=False,
    )

    docs = []

    for r in response.get("results", []):
        content = r.get("content", "")

        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source_type": "web",
                    "source": r.get("url", ""),
                    "url": r.get("url", ""),
                    "title": r.get("title", ""),
                },
            )
        )

    return {
        "docs": docs,
        "source_mode": "web",
        "used_web_search": True,
        "trace": _trace(
            state,
            f"Internet search: {len(docs)} results",
        ),
    }


def generate_from_context(state: RAGState):
    context = _format_context(state.get("relevant_docs", []))

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are CloudOps Sentinel, an enterprise cloud operations "
            "and incident-response copilot. Answer using only the supplied "
            "evidence. Prefer private runbooks, SOPs, architecture notes, "
            "and postmortems when present. If the evidence comes from the "
            "web, clearly label it as external guidance and never present "
            "it as an organization-specific procedure. Do not invent "
            "infrastructure facts, credentials, commands, or incident "
            "history. Provide concise, actionable troubleshooting guidance "
            "and preserve any cautions contained in the evidence.",
        ),
        (
            "human",
            "Question:\n{question}\n\nEvidence:\n{context}",
        ),
    ])

    ans = _llm().invoke(
        prompt.format_messages(
            question=state["question"],
            context=context,
        )
    ).content

    return {
        "answer": ans,
        "context": context,
        "support_retries": 0,
        "trace": _trace(
            state,
            f"Generated answer from {state.get('source_mode', '')} evidence",
        ),
    }


def check_support(state: RAGState):
    parser = PydanticOutputParser(pydantic_object=SupportDecision)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Verify whether every meaningful claim in the answer is "
            "supported by the supplied evidence. Return fully_supported "
            "only when all important claims are grounded; "
            "partially_supported when some claims are grounded but some "
            "are not; no_support when key claims are unsupported. "
            "Evidence excerpts should be short.\n\n{format_instructions}",
        ),
        (
            "human",
            "Question:\n{question}\n\nAnswer:\n{answer}\n\nEvidence:\n{context}",
        ),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser

    out = chain.invoke({
        "question": state["question"],
        "answer": state.get("answer", ""),
        "context": state.get("context", ""),
    })

    return {
        "support_status": out.status,
        "evidence": out.evidence,
        "trace": _trace(
            state,
            f"Support check: {out.status}",
        ),
    }


def route_after_support(
    state: RAGState,
) -> Literal["usefulness", "revise"]:

    if state.get("support_status") == "fully_supported":
        return "usefulness"

    if state.get("support_retries", 0) >= get_settings().max_support_retries:
        return "usefulness"

    return "revise"


def revise_answer(state: RAGState):
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the answer so every factual claim is directly "
            "supported by the provided evidence. Remove unsupported "
            "interpretation and speculation. Still answer the question "
            "naturally; do not mention this verification process.",
        ),
        (
            "human",
            "Question:\n{question}\n\nCurrent answer:\n{answer}\n\nEvidence:\n{context}",
        ),
    ])

    ans = _llm().invoke(
        prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    ).content

    return {
        "answer": ans,
        "support_retries": state.get("support_retries", 0) + 1,
        "trace": _trace(
            state,
            "Revised answer for grounding",
        ),
    }


def check_usefulness(state: RAGState):
    parser = PydanticOutputParser(pydantic_object=UsefulnessDecision)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Judge only whether the answer directly addresses the user's "
            "question. Do not re-grade factual grounding. Return useful "
            "or not_useful and a one-line reason.\n\n{format_instructions}",
        ),
        (
            "human",
            "Question:\n{question}\n\nAnswer:\n{answer}",
        ),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | _llm() | parser

    out = chain.invoke({
        "question": state["question"],
        "answer": state.get("answer", ""),
    })

    return {
        "usefulness": out.status,
        "use_reason": out.reason,
        "trace": _trace(
            state,
            f"Usefulness check: {out.status}",
        ),
    }


def route_after_usefulness(
    state: RAGState,
) -> Literal["end", "rewrite_internal", "rewrite_web", "no_answer"]:

    if state.get("usefulness") == "useful":
        return "end"

    s = get_settings()

    if state.get("source_mode") == "internal":
        if state.get("retrieval_rewrites", 0) < s.max_retrieval_rewrites:
            return "rewrite_internal"

        return "rewrite_web"

    if (
        state.get("source_mode") == "web"
        and state.get("web_rewrites", 0) < s.max_web_rewrites
    ):
        return "rewrite_web"

    return "no_answer"


def no_answer(state: RAGState):
    return {
        "answer": (
            "I could not find enough reliable runbook or external "
            "evidence to recommend a safe troubleshooting action."
        ),
        "source_mode": "none",
        "trace": _trace(
            state,
            "Stopped: no reliable answer found",
        ),
    }


def build_graph():
    g = StateGraph(RAGState)

    g.add_node("contextualize", contextualize_question)
    g.add_node("decide_retrieval", decide_retrieval)
    g.add_node("direct", generate_direct)
    g.add_node("retrieve", retrieve_internal)
    g.add_node("grade", grade_relevance)
    g.add_node("rewrite_internal", rewrite_internal_query)
    g.add_node("rewrite_web", rewrite_web_query)
    g.add_node("web_search", web_search)
    g.add_node("generate", generate_from_context)
    g.add_node("support", check_support)
    g.add_node("revise", revise_answer)
    g.add_node("usefulness", check_usefulness)
    g.add_node("no_answer", no_answer)
    g.add_node("commit_memory", commit_memory)

    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "decide_retrieval")

    g.add_conditional_edges(
        "decide_retrieval",
        route_after_decide,
        {
            "direct": "direct",
            "retrieve": "retrieve",
        },
    )

    g.add_edge("direct", "commit_memory")
    g.add_edge("retrieve", "grade")

    g.add_conditional_edges(
        "grade",
        route_after_relevance,
        {
            "generate": "generate",
            "rewrite_internal": "rewrite_internal",
            "rewrite_web": "rewrite_web",
            "no_answer": "no_answer",
        },
    )

    g.add_edge("rewrite_internal", "retrieve")
    g.add_edge("rewrite_web", "web_search")
    g.add_edge("web_search", "grade")
    g.add_edge("generate", "support")

    g.add_conditional_edges(
        "support",
        route_after_support,
        {
            "usefulness": "usefulness",
            "revise": "revise",
        },
    )

    g.add_edge("revise", "support")

    g.add_conditional_edges(
        "usefulness",
        route_after_usefulness,
        {
            "end": "commit_memory",
            "rewrite_internal": "rewrite_internal",
            "rewrite_web": "rewrite_web",
            "no_answer": "no_answer",
        },
    )

    g.add_edge("no_answer", "commit_memory")
    g.add_edge("commit_memory", END)

    db_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "langgraph_memory.sqlite"
    )

    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(db_path),
        check_same_thread=False,
    )

    checkpointer = SqliteSaver(conn)

    return g.compile(checkpointer=checkpointer)


def _sources(docs: List[Document]):
    seen, out = set(), []

    for d in docs or []:
        m = d.metadata or {}

        typ = (
            "web"
            if m.get("source_type") == "web"
            else "internal"
        )

        key = (
            typ,
            m.get("url") or m.get("source"),
            m.get("page"),
        )

        if key in seen:
            continue

        seen.add(key)

        item = {
            "type": typ,
            "title": m.get("title") or m.get("document_name") or "",
            "source": m.get("source") or "",
            "url": m.get("url") if typ == "web" else None,
            "page": (
                int(m["page"]) + 1
                if typ == "internal" and m.get("page") is not None
                else None
            ),
        }

        out.append(item)

    return out


_graph = None



def run_self_rag(
    question: str,
    thread_id: str,
    include_eval_data: bool = False,
) -> dict:

    global _graph

    if _graph is None:
        _graph = build_graph()

    initial: RAGState = {
        "user_question": question,
        "question": question,
        "memory": [],
        "retrieval_query": question,
        "web_query": "",
        "docs": [],
        "relevant_docs": [],
        "context": "",
        "answer": "",
        "support_status": "",
        "evidence": [],
        "usefulness": "",
        "use_reason": "",
        "support_retries": 0,
        "retrieval_rewrites": 0,
        "web_rewrites": 0,
        "source_mode": "internal",
        "used_web_search": False,
        "trace": [],
    }

    # Initialize telemetry tracking
    telemetry_callback = RAGTelemetryCallback()
    request_start = time.perf_counter()

    # Execute LangGraph with telemetry and LangSmith tracing
    result = _graph.invoke(
        initial,
        config={
            "callbacks": [telemetry_callback],
            "run_name": "cloudops-self-rag",
            "tags": [
                "cloudops-sentinel",
                "self-rag",
                "rag-pipeline",
            ],
            "metadata": {
                "component": "self-rag",
                "thread_id": thread_id,
                "project": "cloudops-sentinel-v2",
            },
            "configurable": {
                "thread_id": thread_id,
            },
            "recursion_limit": 60,
        },
    )

    # Calculate measured latency
    total_latency_ms = (
        time.perf_counter() - request_start
    ) * 1000

    mode = result.get("source_mode", "none")

    route = {
        "internal": "Private Runbooks",
        "web": "Internet Search",
        "direct": "General Knowledge",
        "none": "No Reliable Evidence",
    }.get(mode, mode)

    # Build telemetry response
    telemetry = {
        "total_latency_ms": round(total_latency_ms, 2),
        "retrieval_latency_ms": (
            round(result.get("retrieval_latency_ms"), 2)
            if result.get("retrieval_latency_ms") is not None
            else None
        ),
        "llm_latency_ms": round(
            telemetry_callback.llm_latency_ms, 2
        ),
        "prompt_tokens": telemetry_callback.prompt_tokens,
        "completion_tokens": telemetry_callback.completion_tokens,
        "total_tokens": telemetry_callback.total_tokens,
        "estimated_cost_usd": None,
    }

    response = {
        "answer": result.get("answer", ""),
        "route": route,
        "used_web_search": bool(result.get("used_web_search")),
        "support_status": result.get("support_status", ""),
        "usefulness": result.get("usefulness", ""),
        "sources": _sources(result.get("relevant_docs", [])),
        "trace": result.get("trace", []),
        "thread_id": thread_id,
        "memory_turns": len(result.get("memory", [])),
        "telemetry": telemetry,
    }

    # Additional data is returned only when explicitly requested.
    if include_eval_data:

        response["contexts"] = [
            doc.page_content
            for doc in result.get("relevant_docs", [])
            if doc.page_content
        ]

        response["retrieval_contexts"] = [
            doc.page_content
            for doc in result.get("docs", [])
            if doc.page_content
        ]

    return response
