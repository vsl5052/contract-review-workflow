from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ClauseCategory(StrEnum):
    CONFIDENTIALITY = "confidentiality"
    LIABILITY = "liability"
    INDEMNIFICATION = "indemnification"
    IP_OWNERSHIP = "ip_ownership"
    DATA_PRIVACY = "data_privacy"
    TERMINATION = "termination"
    GOVERNING_LAW = "governing_law"
    PAYMENT = "payment"
    OTHER = "other"


class ContractClause(BaseModel):
    clause_id: str
    section_ref: str
    title: str
    category: ClauseCategory
    text: str
    page_hint: int | None = Field(default=None, ge=1)


class PolicyCitation(BaseModel):
    policy_id: str
    section: str
    excerpt: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class ClauseRiskFinding(BaseModel):
    clause_id: str
    risk_level: RiskLevel
    summary: str
    recommended_redline: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[PolicyCitation] = Field(default_factory=list)
    needs_revision: bool = False

    @model_validator(mode="after")
    def flag_missing_citations(self) -> ClauseRiskFinding:
        # Rather than rejecting high-risk drafts early, mark them for a retrieval retry loop.
        if self.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL) and not self.citations:
            self.needs_revision = True
        return self


class HumanReviewDecision(BaseModel):
    approved: bool
    reviewer: str
    notes: str = ""
    overridden_risk_levels: dict[str, RiskLevel] = Field(default_factory=dict)


class ContractRiskReport(BaseModel):
    document_name: str
    contract_type: str
    overall_risk: RiskLevel
    executive_summary: str
    findings: list[ClauseRiskFinding] = Field(default_factory=list)
    requires_human_signoff: bool = True
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
