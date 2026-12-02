from __future__ import annotations

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from contract_review.checkpointing import CheckpointerHandle
from contract_review.config import Settings, get_settings
from contract_review.graph import build_review_graph, resume_review, start_review
from contract_review.llm import ClauseAssessor, build_assessor
from contract_review.parsing import parse_policy_nodes
from contract_review.retrieval import HybridPolicyRetriever
from contract_review.schemas import ContractRiskReport, HumanReviewDecision


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    indexed_policies: int


class IngestRequest(BaseModel):
    policy_path: str | None = None
    policy_text: str | None = None
    source_name: str = Field(default="inline_policy.md")

    @model_validator(mode="after")
    def _require_source(self) -> IngestRequest:
        if not self.policy_path and not (self.policy_text and self.policy_text.strip()):
            raise ValueError("Provide either policy_path or non-empty policy_text.")
        return self


class IngestResponse(BaseModel):
    indexed_nodes: int
    total_indexed: int


class ReviewStartRequest(BaseModel):
    contract_path: str | None = None
    contract_text: str | None = None
    document_name: str = Field(default="inline_contract.md")
    thread_id: str | None = None
    max_revisions: int = Field(default=2, ge=0, le=5)

    @model_validator(mode="after")
    def _require_contract(self) -> ReviewStartRequest:
        if not self.contract_path and not (self.contract_text and self.contract_text.strip()):
            raise ValueError("Provide either contract_path or non-empty contract_text.")
        return self


class ReviewStatusResponse(BaseModel):
    thread_id: str
    status: Literal["awaiting_approval", "completed"]
    interrupt: dict[str, Any] | None = None
    report: ContractRiskReport | None = None


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    raw = result.get("__interrupt__")
    if not raw:
        return None
    first = raw[0]
    value = getattr(first, "value", first)
    if isinstance(value, dict):
        return value
    return {"value": value}


def create_app(
    settings: Settings | None = None,
    retriever: HybridPolicyRetriever | None = None,
    assessor: ClauseAssessor | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        policy_retriever = retriever or HybridPolicyRetriever(persist_dir=cfg.chroma_persist_dir)
        clause_assessor = assessor or build_assessor(cfg, retriever=policy_retriever)
        with CheckpointerHandle(cfg.database_url) as saver:
            app_instance.state.settings = cfg
            app_instance.state.retriever = policy_retriever
            app_instance.state.assessor = clause_assessor
            app_instance.state.graph = build_review_graph(
                policy_retriever,
                clause_assessor,
                checkpointer=saver,
            )
            yield

    application = FastAPI(
        title="Contract Review Workflow API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        policy_retriever: HybridPolicyRetriever = request.app.state.retriever
        active_cfg: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            llm_provider=str(active_cfg.llm_provider),
            indexed_policies=policy_retriever.indexed_count,
        )

    @application.post("/ingest", response_model=IngestResponse)
    def ingest_policy(body: IngestRequest, request: Request) -> IngestResponse:
        policy_retriever: HybridPolicyRetriever = request.app.state.retriever
        if body.policy_path:
            target = Path(body.policy_path)
            if not target.is_file():
                raise HTTPException(status_code=404, detail=f"Policy file not found: {target}")
            nodes = parse_policy_nodes(target)
        else:
            safe_name = Path(body.source_name).name or "inline_policy.md"
            with tempfile.TemporaryDirectory() as tmp_dir:
                temp_file = Path(tmp_dir) / safe_name
                temp_file.write_text(body.policy_text or "", encoding="utf-8")
                nodes = parse_policy_nodes(temp_file)

        indexed_now = policy_retriever.index_nodes(nodes)
        return IngestResponse(
            indexed_nodes=indexed_now,
            total_indexed=policy_retriever.indexed_count,
        )

    @application.post("/reviews", response_model=ReviewStatusResponse)
    def create_review(body: ReviewStartRequest, request: Request) -> ReviewStatusResponse:
        graph = request.app.state.graph
        thread_id = body.thread_id or uuid4().hex[:12]

        if body.contract_path:
            target = Path(body.contract_path)
            if not target.is_file():
                raise HTTPException(status_code=404, detail=f"Contract file not found: {target}")
            result = start_review(
                graph,
                target,
                thread_id=thread_id,
                max_revisions=body.max_revisions,
            )
        else:
            safe_name = Path(body.document_name).name or "inline_contract.md"
            with tempfile.TemporaryDirectory() as tmp_dir:
                temp_file = Path(tmp_dir) / safe_name
                temp_file.write_text(body.contract_text or "", encoding="utf-8")
                result = start_review(
                    graph,
                    temp_file,
                    thread_id=thread_id,
                    max_revisions=body.max_revisions,
                )

        interrupt_payload = _extract_interrupt_payload(result)
        if interrupt_payload is not None:
            return ReviewStatusResponse(
                thread_id=thread_id,
                status="awaiting_approval",
                interrupt=interrupt_payload,
                report=None,
            )
        return ReviewStatusResponse(
            thread_id=thread_id,
            status="completed",
            interrupt=None,
            report=result.get("report"),
        )

    @application.post("/reviews/{thread_id}/approve", response_model=ReviewStatusResponse)
    def approve_review(
        thread_id: str,
        decision: HumanReviewDecision,
        request: Request,
    ) -> ReviewStatusResponse:
        graph = request.app.state.graph
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot or not snapshot.values or not snapshot.next:
            raise HTTPException(
                status_code=404,
                detail=f"No paused review found for thread_id '{thread_id}'.",
            )

        resumed = resume_review(graph, thread_id=thread_id, decision=decision)
        return ReviewStatusResponse(
            thread_id=thread_id,
            status="completed",
            interrupt=None,
            report=resumed.get("report"),
        )

    return application


app = create_app()
