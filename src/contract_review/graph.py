from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from contract_review.llm import ClauseAssessor
from contract_review.parsing import extract_contract_clauses
from contract_review.retrieval import HybridPolicyRetriever
from contract_review.schemas import (
    ClauseRiskFinding,
    ContractClause,
    ContractRiskReport,
    HumanReviewDecision,
    PolicyCitation,
    RiskLevel,
)

_RISK_ORDER: dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


class ReviewGraphState(TypedDict, total=False):
    document_path: str
    document_name: str
    contract_type: str
    clauses: list[ContractClause]
    policy_hits: dict[str, list[PolicyCitation]]
    findings: list[ClauseRiskFinding]
    revision_count: int
    max_revisions: int
    human_decision: HumanReviewDecision | None
    report: ContractRiskReport | None


def _infer_contract_type(document_name: str, clauses: list[ContractClause]) -> str:
    lowered = f"{document_name} {' '.join(c.title for c in clauses[:3])}".lower()
    if "nda" in lowered or "non-disclosure" in lowered:
        return "NDA"
    if "msa" in lowered or "subscription" in lowered or "service level" in lowered:
        return "MSA"
    return "Commercial Agreement"


def _flagged_clause_ids(findings: list[ClauseRiskFinding]) -> set[str]:
    return {
        finding.clause_id
        for finding in findings
        if finding.needs_revision or finding.confidence < 0.65
    }


def _highest_risk(findings: list[ClauseRiskFinding]) -> RiskLevel:
    if not findings:
        return RiskLevel.LOW
    return max((f.risk_level for f in findings), key=lambda level: _RISK_ORDER[level])


def build_review_graph(
    retriever: HybridPolicyRetriever,
    assessor: ClauseAssessor,
    checkpointer: Any,
) -> Any:
    def extract_clauses_node(state: ReviewGraphState) -> dict[str, Any]:
        doc_path = Path(state["document_path"])
        clauses = extract_contract_clauses(doc_path)
        return {
            "document_name": doc_path.name,
            "contract_type": _infer_contract_type(doc_path.name, clauses),
            "clauses": clauses,
            "policy_hits": state.get("policy_hits") or {},
            "findings": state.get("findings") or [],
            "revision_count": state.get("revision_count", 0),
        }

    def retrieve_policy_node(state: ReviewGraphState) -> dict[str, Any]:
        clauses = state.get("clauses") or []
        prior_findings = state.get("findings") or []
        prior_hits = dict(state.get("policy_hits") or {})
        current_revision = state.get("revision_count", 0)

        if not prior_findings:
            hits = {
                clause.clause_id: retriever.retrieve(
                    f"{clause.category.value} {clause.title} {clause.text[:240]}",
                    top_k=3,
                )
                for clause in clauses
            }
            return {"policy_hits": hits, "revision_count": current_revision}

        flagged = _flagged_clause_ids(prior_findings)
        for clause in clauses:
            if clause.clause_id in flagged:
                prior_hits[clause.clause_id] = retriever.retrieve(
                    f"{clause.category.value} {clause.title} policy compliance threshold {clause.text[:280]}",
                    top_k=5,
                )
        return {"policy_hits": prior_hits, "revision_count": current_revision + 1}

    def assess_risk_node(state: ReviewGraphState) -> dict[str, Any]:
        clauses = state.get("clauses") or []
        policy_hits = state.get("policy_hits") or {}
        prior_findings = {f.clause_id: f for f in (state.get("findings") or [])}
        revision_attempt = state.get("revision_count", 0)
        flagged = _flagged_clause_ids(list(prior_findings.values())) if prior_findings else None

        updated: list[ClauseRiskFinding] = []
        for clause in clauses:
            if flagged is not None and clause.clause_id not in flagged:
                updated.append(prior_findings[clause.clause_id])
                continue
            citations = policy_hits.get(clause.clause_id, [])
            updated.append(
                assessor.assess(clause, citations, revision_attempt=revision_attempt)
            )
        return {"findings": updated}

    def route_after_assessment(
        state: ReviewGraphState,
    ) -> Literal["retrieve_policy", "human_approval"]:
        findings = state.get("findings") or []
        revision_count = state.get("revision_count", 0)
        max_revisions = state.get("max_revisions", 2)
        if _flagged_clause_ids(findings) and revision_count < max_revisions:
            return "retrieve_policy"
        return "human_approval"

    def human_approval_node(state: ReviewGraphState) -> dict[str, Any]:
        findings = state.get("findings") or []
        flagged_summary = [
            {
                "clause_id": f.clause_id,
                "risk_level": f.risk_level.value,
                "summary": f.summary,
                "recommended_redline": f.recommended_redline,
                "citations": [c.policy_id for c in f.citations],
            }
            for f in findings
            if f.risk_level != RiskLevel.LOW or f.needs_revision
        ]
        raw_decision = interrupt(
            {
                "document_name": state.get("document_name", ""),
                "contract_type": state.get("contract_type", ""),
                "revision_count": state.get("revision_count", 0),
                "flagged_clauses": flagged_summary,
            }
        )
        decision = HumanReviewDecision.model_validate(raw_decision)
        return {"human_decision": decision}

    def finalize_report_node(state: ReviewGraphState) -> dict[str, Any]:
        findings = [f.model_copy(deep=True) for f in (state.get("findings") or [])]
        decision = state.get("human_decision")
        if decision and decision.overridden_risk_levels:
            for finding in findings:
                override = decision.overridden_risk_levels.get(finding.clause_id)
                if override is not None:
                    finding.risk_level = override

        overall = _highest_risk(findings)
        elevated = sum(
            1 for f in findings if f.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        )
        reviewer_note = f" Reviewed by {decision.reviewer}." if decision else ""
        exec_summary = (
            f"Evaluated {len(findings)} clauses in {state.get('document_name', 'document')}; "
            f"{elevated} high/critical finding(s); overall risk rated {overall.value}.{reviewer_note}"
        )

        report = ContractRiskReport(
            document_name=state.get("document_name", ""),
            contract_type=state.get("contract_type", "Commercial Agreement"),
            overall_risk=overall,
            executive_summary=exec_summary,
            findings=findings,
            requires_human_signoff=not (decision.approved if decision else False),
        )
        return {"findings": findings, "report": report}

    graph = StateGraph(ReviewGraphState)
    graph.add_node("extract_clauses", extract_clauses_node)
    graph.add_node("retrieve_policy", retrieve_policy_node)
    graph.add_node("assess_risk", assess_risk_node)
    graph.add_node("human_approval", human_approval_node)
    graph.add_node("finalize_report", finalize_report_node)

    graph.add_edge(START, "extract_clauses")
    graph.add_edge("extract_clauses", "retrieve_policy")
    graph.add_edge("retrieve_policy", "assess_risk")
    graph.add_conditional_edges(
        "assess_risk",
        route_after_assessment,
        {
            "retrieve_policy": "retrieve_policy",
            "human_approval": "human_approval",
        },
    )
    graph.add_edge("human_approval", "finalize_report")
    graph.add_edge("finalize_report", END)

    return graph.compile(checkpointer=checkpointer)


def start_review(
    compiled_graph: Any,
    document_path: Path | str,
    thread_id: str,
    max_revisions: int = 2,
) -> dict[str, Any]:
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    return compiled_graph.invoke(
        {"document_path": str(document_path), "max_revisions": max_revisions},
        config=config,
    )


def resume_review(
    compiled_graph: Any,
    thread_id: str,
    decision: HumanReviewDecision,
) -> dict[str, Any]:
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    return compiled_graph.invoke(
        Command(resume=decision.model_dump(mode="json")),
        config=config,
    )
