from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from contract_review.cli import app
from contract_review.parsing import extract_contract_clauses, parse_policy_nodes
from contract_review.retrieval import HybridPolicyRetriever
from contract_review.schemas import ClauseCategory

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
PLAYBOOK_PATH = FIXTURES_DIR / "policies" / "legal_review_playbook.md"
NDA_PATH = FIXTURES_DIR / "contracts" / "sample_mutual_nda.md"
MSA_PATH = FIXTURES_DIR / "contracts" / "sample_vendor_msa.md"


def test_playbook_parsing_preserves_threshold_table_and_policy_sections() -> None:
    nodes = parse_policy_nodes(PLAYBOOK_PATH)
    assert len(nodes) >= 5

    table_nodes = [n for n in nodes if n.metadata.get("has_table")]
    assert len(table_nodes) == 1
    matrix_text = table_nodes[0].get_content()
    for pid in ("POL-CONF-01", "POL-LIAB-02", "POL-DATA-03", "POL-IP-04", "POL-TERM-05"):
        assert pid in matrix_text

    section_ids = {n.metadata.get("policy_id") for n in nodes}
    assert {"POL-CONF-01", "POL-LIAB-02", "POL-DATA-03", "POL-TERM-05"}.issubset(section_ids)


def test_msa_clause_extraction_keeps_sla_table_and_categories() -> None:
    clauses = extract_contract_clauses(MSA_PATH)
    assert len(clauses) == 5

    sla_clause = clauses[0]
    assert sla_clause.section_ref == "1"
    assert sla_clause.category == ClauseCategory.PAYMENT
    assert "| Standard | $2,400 |" in sla_clause.text
    assert "| Enterprise Plus | $9,500 |" in sla_clause.text

    categories = {c.section_ref: c.category for c in clauses}
    assert categories["2"] == ClauseCategory.TERMINATION
    assert categories["3"] == ClauseCategory.LIABILITY
    assert categories["4"] == ClauseCategory.DATA_PRIVACY
    assert categories["5"] == ClauseCategory.IP_OWNERSHIP


def test_nda_clause_extraction_extracts_all_numbered_sections() -> None:
    clauses = extract_contract_clauses(NDA_PATH)
    assert len(clauses) == 5
    assert [c.section_ref for c in clauses] == ["1", "2", "3", "4", "5"]
    assert clauses[2].category == ClauseCategory.CONFIDENTIALITY
    assert clauses[4].category == ClauseCategory.GOVERNING_LAW


def test_hybrid_policy_retriever_ranks_relevant_policies() -> None:
    retriever = HybridPolicyRetriever(collection_name="test_playbook", in_memory=True)
    indexed = retriever.index_nodes(parse_policy_nodes(PLAYBOOK_PATH))
    assert indexed >= 5

    cases = [
        ("five year survival residual knowledge confidential information", "POL-CONF-01"),
        ("asymmetric uncapped consequential damages liability cap", "POL-LIAB-02"),
        ("cross-border subprocessor notice without prior written consent", "POL-DATA-03"),
        ("60 days non-renewal notice foreign seat Singapore arbitration", "POL-TERM-05"),
    ]
    for query, expected_id in cases:
        hits = retriever.retrieve(query, top_k=3)
        assert hits
        assert all(0.0 < hit.relevance_score <= 1.0 for hit in hits)
        returned_ids = {hit.policy_id for hit in hits}
        assert expected_id in returned_ids


def test_cli_ingest_and_query_roundtrip(tmp_path: Path) -> None:
    runner = CliRunner()
    chroma_dir = tmp_path / "chroma"

    ingest_res = runner.invoke(
        app,
        ["ingest-policies", str(PLAYBOOK_PATH), "--persist-dir", str(chroma_dir)],
    )
    assert ingest_res.exit_code == 0, ingest_res.output
    assert "Indexed" in ingest_res.output
    assert "1 with tables" in ingest_res.output

    query_res = runner.invoke(
        app,
        ["query-policy", "uncapped consequential liability", "--persist-dir", str(chroma_dir), "--top-k", "2"],
    )
    assert query_res.exit_code == 0, query_res.output
    assert "POL-LIAB-02" in query_res.output
