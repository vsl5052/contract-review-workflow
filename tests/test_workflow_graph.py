from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from contract_review import (
    CheckpointerHandle,
    ClauseRiskFinding,
    ContractClause,
    ContractRiskReport,
    DeterministicMockAssessor,
    HumanReviewDecision,
    HybridPolicyRetriever,
    PolicyCitation,
    RiskLevel,
    Settings,
    build_chat_model,
    build_policy_lookup_tool,
    build_review_graph,
    parse_policy_nodes,
    resume_review,
    start_review,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
PLAYBOOK_PATH = FIXTURES_DIR / "policies" / "legal_review_playbook.md"
NDA_PATH = FIXTURES_DIR / "contracts" / "sample_mutual_nda.md"
MSA_PATH = FIXTURES_DIR / "contracts" / "sample_vendor_msa.md"


class _AlwaysUncitedAssessor:
    def assess(
        self,
        clause: ContractClause,
        citations: Sequence[PolicyCitation],
        revision_attempt: int = 0,
    ) -> ClauseRiskFinding:
        return ClauseRiskFinding(
            clause_id=clause.clause_id,
            risk_level=RiskLevel.HIGH,
            summary="Synthetic uncited finding to test max_revisions bound.",
            recommended_redline="Require policy review.",
            confidence=0.5,
            citations=[],
        )


def test_policy_lookup_tool_queries_hybrid_retriever() -> None:
    retriever = HybridPolicyRetriever(collection_name="test_tool_playbook", in_memory=True)
    retriever.index_nodes(parse_policy_nodes(PLAYBOOK_PATH))
    tool = build_policy_lookup_tool(retriever)

    output = tool.invoke({"query": "60 days non-renewal notice", "top_k": 2})
    assert "POL-TERM-05" in output


def test_review_graph_pauses_at_interrupt_and_resumes_with_overrides(tmp_path: Path) -> None:
    retriever = HybridPolicyRetriever(collection_name="test_msa_graph", in_memory=True)
    retriever.index_nodes(parse_policy_nodes(PLAYBOOK_PATH))
    assessor = DeterministicMockAssessor()
    db_url = f"sqlite:///{(tmp_path / 'checkpoints.db').as_posix()}"

    with CheckpointerHandle(db_url) as saver:
        graph = build_review_graph(retriever=retriever, assessor=assessor, checkpointer=saver)
        paused = start_review(graph, MSA_PATH, thread_id="msa-review-1")

    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    assert interrupt_payload["document_name"] == "sample_vendor_msa.md"
    assert interrupt_payload["contract_type"] == "MSA"
    assert len(interrupt_payload["flagged_clauses"]) >= 3

    # Reopen against the same SQLite DB file to confirm checkpoint durability across instances.
    decision = HumanReviewDecision(
        approved=True,
        reviewer="legal-counsel",
        notes="Accept 60-day notice if uplift cap negotiated later.",
        overridden_risk_levels={"CL-2": RiskLevel.MEDIUM},
    )
    with CheckpointerHandle(db_url) as saver2:
        graph2 = build_review_graph(retriever=retriever, assessor=assessor, checkpointer=saver2)
        completed = resume_review(graph2, thread_id="msa-review-1", decision=decision)

    report = completed["report"]
    assert isinstance(report, ContractRiskReport)
    assert report.requires_human_signoff is False
    assert report.overall_risk == RiskLevel.CRITICAL

    findings_by_id = {f.clause_id: f for f in report.findings}
    assert findings_by_id["CL-2"].risk_level == RiskLevel.MEDIUM
    assert findings_by_id["CL-3"].risk_level == RiskLevel.CRITICAL
    for finding in report.findings:
        if finding.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            assert finding.citations


def test_review_graph_loops_on_missing_citations_until_resolved(tmp_path: Path) -> None:
    retriever = HybridPolicyRetriever(collection_name="test_nda_revision", in_memory=True)
    retriever.index_nodes(parse_policy_nodes(PLAYBOOK_PATH))
    assessor = DeterministicMockAssessor(simulate_missing_citation_first_pass=True)
    db_url = f"sqlite:///{(tmp_path / 'rev.db').as_posix()}"

    with CheckpointerHandle(db_url) as saver:
        graph = build_review_graph(retriever=retriever, assessor=assessor, checkpointer=saver)
        paused = start_review(graph, NDA_PATH, thread_id="nda-rev-1", max_revisions=2)
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["revision_count"] >= 1

        completed = resume_review(
            graph,
            thread_id="nda-rev-1",
            decision=HumanReviewDecision(approved=True, reviewer="counsel"),
        )
        assert completed["report"].overall_risk == RiskLevel.HIGH
        assert completed["revision_count"] >= 1


def test_review_graph_respects_max_revisions_cutoff(tmp_path: Path) -> None:
    retriever = HybridPolicyRetriever(collection_name="test_cutoff", in_memory=True)
    retriever.index_nodes(parse_policy_nodes(PLAYBOOK_PATH))
    db_url = f"sqlite:///{(tmp_path / 'cutoff.db').as_posix()}"

    with CheckpointerHandle(db_url) as saver:
        graph = build_review_graph(
            retriever=retriever,
            assessor=_AlwaysUncitedAssessor(),
            checkpointer=saver,
        )
        paused = start_review(graph, NDA_PATH, thread_id="nda-cap", max_revisions=1)
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["revision_count"] == 1


def test_build_chat_model_validates_missing_gemini_key() -> None:
    settings = Settings(llm_provider="gemini", google_api_key="")
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        build_chat_model(settings)
