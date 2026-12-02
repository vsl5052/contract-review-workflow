from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from contract_review.config import Settings
from contract_review.retrieval import HybridPolicyRetriever
from contract_review.schemas import (
    ClauseCategory,
    ClauseRiskFinding,
    ContractClause,
    PolicyCitation,
    RiskLevel,
)


class ClauseAssessor(Protocol):
    def assess(
        self,
        clause: ContractClause,
        citations: Sequence[PolicyCitation],
        revision_attempt: int = 0,
    ) -> ClauseRiskFinding: ...


def build_chat_model(settings: Settings) -> BaseChatModel:
    settings.validate_provider_credentials()
    if settings.llm_provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.0,
        )
    if settings.llm_provider == "openai":
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.0,
        )
    if settings.llm_provider == "ollama":
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.0,
        )
    raise ValueError("LLM_PROVIDER=mock uses DeterministicMockAssessor directly.")


def build_policy_lookup_tool(retriever: HybridPolicyRetriever) -> BaseTool:
    @tool("lookup_compliance_policy")
    def lookup_compliance_policy(query: str, top_k: int = 3) -> str:
        """Look up relevant internal legal playbook rules for a contract clause."""
        hits = retriever.retrieve(query, top_k=top_k)
        if not hits:
            return "No matching policy rules found."
        lines = [
            f"[{hit.policy_id} | {hit.section} | score={hit.relevance_score:.2f}] {hit.excerpt}"
            for hit in hits
        ]
        return "\n".join(lines)

    return lookup_compliance_policy


_ASSESSMENT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a commercial legal reviewer evaluating a single contract clause against internal policy rules. "
            "Cite concrete policy IDs from the provided context and suggest minimal, actionable redlines.",
        ),
        (
            "human",
            "Clause ID: {clause_id}\n"
            "Section: {section_ref} - {title}\n"
            "Category: {category}\n"
            "Clause Text:\n{clause_text}\n\n"
            "Retrieved Playbook Context:\n{policy_context}",
        ),
    ]
)


class StructuredClauseAssessor:
    """Runs LangChain BaseChatModel with Pydantic structured output binding."""

    def __init__(self, chat_model: BaseChatModel) -> None:
        self._structured_llm = chat_model.with_structured_output(ClauseRiskFinding)

    def assess(
        self,
        clause: ContractClause,
        citations: Sequence[PolicyCitation],
        revision_attempt: int = 0,
    ) -> ClauseRiskFinding:
        policy_context = (
            "\n".join(
                f"- {c.policy_id} ({c.section}, score={c.relevance_score:.2f}): {c.excerpt}"
                for c in citations
            )
            or "No playbook citations retrieved."
        )
        messages = _ASSESSMENT_PROMPT.format_messages(
            clause_id=clause.clause_id,
            section_ref=clause.section_ref,
            title=clause.title,
            category=clause.category.value,
            clause_text=clause.text,
            policy_context=policy_context,
        )
        finding = self._structured_llm.invoke(messages)
        if isinstance(finding, ClauseRiskFinding):
            if not finding.citations and citations:
                finding.citations = list(citations)
                finding.needs_revision = False
            return finding
        return ClauseRiskFinding.model_validate(finding)


class DeterministicMockAssessor:
    """Offline rule-based assessor for deterministic workflow tests without external LLM calls."""

    def __init__(self, simulate_missing_citation_first_pass: bool = False) -> None:
        self.simulate_missing_citation_first_pass = simulate_missing_citation_first_pass
        self._omitted_once = False

    def assess(
        self,
        clause: ContractClause,
        citations: Sequence[PolicyCitation],
        revision_attempt: int = 0,
    ) -> ClauseRiskFinding:
        lower = clause.text.lower()
        risk_level = RiskLevel.LOW
        summary = "Matches standard commercial baseline with no material deviations."
        redline = ""

        if "residual knowledge" in lower or "five (5) years" in lower:
            risk_level = RiskLevel.HIGH
            summary = "Broad residual memory carveout or 5-year survival exceeds 3-year playbook threshold."
            redline = "Limit survival to 3 years and remove residual knowledge carveout for technical architecture."
        elif "waives any cap on consequential" in lower or ("six (6) months" in lower and "carveout" in lower) or "preceding six (6) months" in lower and "waives any cap" in lower:
            risk_level = RiskLevel.CRITICAL
            summary = "Asymmetric carveout removes consequential damages cap on Customer alone."
            redline = "Restore mutual exclusion of consequential damages and raise aggregate cap to 12 months fees."
        elif "sixty (60) days" in lower or "12%" in lower:
            risk_level = RiskLevel.HIGH
            summary = "60-day auto-renewal notice window and 12% uplift exceed playbook cap."
            redline = "Set non-renewal notice to 30 days and cap renewal uplift at 5%."
        elif "ten (10) days" in lower and "subprocessor" in lower:
            risk_level = RiskLevel.HIGH
            summary = "10-day website notice for cross-border subprocessors lacks prior objection window."
            redline = "Require 30 days advance written email notice with Customer objection right and DPA."
        elif "singapore" in lower and "arbitration" in lower:
            risk_level = RiskLevel.MEDIUM
            summary = "Foreign arbitration seat (Singapore) requires General Counsel approval."
            redline = "Amend governing law and venue to India (Mumbai) or mutually agreed home forum."
        elif "provider owns all aggregated" in lower or "workflow improvements derived from customer" in lower:
            risk_level = RiskLevel.HIGH
            summary = "Vendor ownership over customer workflow improvements conflicts with IP retention rules."
            redline = "Restrict vendor ownership strictly to anonymized uptime telemetry; Customer retains derived logic."
        elif clause.category in (ClauseCategory.PAYMENT, ClauseCategory.CONFIDENTIALITY) and risk_level == RiskLevel.LOW:
            risk_level = RiskLevel.LOW

        applied_citations = list(citations)
        # Allows tests to exercise LangGraph's citation-revision edge deterministically.
        if (
            self.simulate_missing_citation_first_pass
            and revision_attempt == 0
            and not self._omitted_once
            and risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        ):
            self._omitted_once = True
            applied_citations = []

        return ClauseRiskFinding(
            clause_id=clause.clause_id,
            risk_level=risk_level,
            summary=summary,
            recommended_redline=redline,
            confidence=0.92 if applied_citations else 0.78,
            citations=applied_citations,
        )


def build_assessor(settings: Settings) -> ClauseAssessor:
    if settings.llm_provider == "mock":
        return DeterministicMockAssessor()
    return StructuredClauseAssessor(build_chat_model(settings))
