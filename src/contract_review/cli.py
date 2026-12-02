from __future__ import annotations

from pathlib import Path
from typing import Any, get_args
from uuid import uuid4

import typer

from contract_review.checkpointing import CheckpointerHandle
from contract_review.config import LLMProvider, Settings, get_settings
from contract_review.graph import build_review_graph, resume_review, start_review
from contract_review.llm import build_assessor
from contract_review.parsing import parse_policy_nodes
from contract_review.retrieval import HybridPolicyRetriever
from contract_review.schemas import HumanReviewDecision, RiskLevel

app = typer.Typer(
    help="CLI tools for ingesting legal playbooks and running contract compliance reviews."
)

_SUPPORTED_EXTS = {".md", ".markdown", ".txt", ".pdf"}
_VALID_PROVIDERS = set(get_args(LLMProvider))


def _collect_policy_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS
        )
    raise typer.BadParameter(f"Path does not exist: {target}")


def _resolve_settings(
    provider: str | None,
    persist_dir: Path | None,
    db_url: str | None,
) -> Settings:
    settings = get_settings()
    updates: dict[str, Any] = {}
    if provider is not None:
        normalized = provider.strip().lower()
        if normalized not in _VALID_PROVIDERS:
            raise typer.BadParameter(
                f"Invalid provider '{provider}'. Choose from: {', '.join(sorted(_VALID_PROVIDERS))}."
            )
        updates["llm_provider"] = normalized
    if persist_dir is not None:
        updates["chroma_persist_dir"] = str(persist_dir)
    if db_url is not None:
        updates["database_url"] = db_url
    return settings.model_copy(update=updates) if updates else settings


def _parse_overrides(raw_overrides: list[str] | None) -> dict[str, RiskLevel]:
    parsed: dict[str, RiskLevel] = {}
    for entry in raw_overrides or []:
        if "=" not in entry:
            raise typer.BadParameter(
                f"Invalid override '{entry}'. Expected format CLAUSE_ID=risk_level (e.g. CL-2=medium)."
            )
        clause_id, raw_level = entry.split("=", 1)
        clause_id = clause_id.strip()
        if not clause_id:
            raise typer.BadParameter(f"Missing clause ID in override '{entry}'.")
        try:
            parsed[clause_id] = RiskLevel(raw_level.strip().lower())
        except ValueError as exc:
            valid = ", ".join(level.value for level in RiskLevel)
            raise typer.BadParameter(
                f"Invalid risk level '{raw_level}' in '{entry}'. Choose from: {valid}."
            ) from exc
    return parsed


@app.command("ingest-policies")
def ingest_policies(
    path: Path = typer.Argument(..., help="Policy Markdown/PDF file or directory to ingest."),
    persist_dir: str | None = typer.Option(
        None, "--persist-dir", help="Override ChromaDB persistence directory."
    ),
) -> None:
    files = _collect_policy_files(path)
    if not files:
        typer.echo(f"No supported policy files found under {path}")
        raise typer.Exit(code=1)

    settings = get_settings()
    all_nodes = []
    for file_path in files:
        all_nodes.extend(parse_policy_nodes(file_path))

    target_dir = persist_dir or settings.chroma_persist_dir
    retriever = HybridPolicyRetriever(persist_dir=target_dir)
    count = retriever.index_nodes(all_nodes)
    table_nodes = sum(1 for node in all_nodes if node.metadata.get("has_table"))
    typer.echo(
        f"Indexed {count} policy nodes ({table_nodes} with tables) from {len(files)} file(s) into {target_dir}"
    )


@app.command("query-policy")
def query_policy(
    query: str = typer.Argument(..., help="Contract clause or policy lookup query."),
    top_k: int = typer.Option(3, "--top-k", min=1, max=10, help="Number of policy hits."),
    persist_dir: str | None = typer.Option(
        None, "--persist-dir", help="Override ChromaDB persistence directory."
    ),
) -> None:
    settings = get_settings()
    target_dir = persist_dir or settings.chroma_persist_dir
    retriever = HybridPolicyRetriever(persist_dir=target_dir)
    if retriever.indexed_count == 0:
        typer.echo(f"No policy index found in {target_dir}. Run `crw ingest-policies <path>` first.")
        raise typer.Exit(code=1)

    citations = retriever.retrieve(query, top_k=top_k)
    if not citations:
        typer.echo("No matching policy citations found.")
        return

    for idx, citation in enumerate(citations, start=1):
        preview = " ".join(citation.excerpt.splitlines())
        typer.echo(
            f"[{idx}] {citation.policy_id} | {citation.section} (score={citation.relevance_score:.3f})\n"
            f"    {preview}"
        )


@app.command("review")
def review(
    contract_path: Path = typer.Argument(..., help="Contract Markdown, text, or PDF file to review."),
    thread_id: str | None = typer.Option(
        None, "--thread-id", help="Checkpoint thread identifier (generated if omitted)."
    ),
    provider: str | None = typer.Option(
        None, "--provider", help="LLM provider override (gemini, openai, ollama, mock)."
    ),
    persist_dir: Path | None = typer.Option(
        None, "--persist-dir", help="Override ChromaDB persistence directory."
    ),
    db_url: str | None = typer.Option(
        None, "--db-url", help="Override LangGraph checkpoint database URL."
    ),
    max_revisions: int = typer.Option(
        2, "--max-revisions", min=0, max=5, help="Maximum self-correction citation loops."
    ),
) -> None:
    if not contract_path.is_file():
        typer.echo(f"Contract file not found: {contract_path}")
        raise typer.Exit(code=1)

    cfg = _resolve_settings(provider, persist_dir, db_url)
    retriever = HybridPolicyRetriever(persist_dir=cfg.chroma_persist_dir)
    if retriever.indexed_count == 0:
        typer.echo(
            f"No policy index found in {cfg.chroma_persist_dir}. Run `crw ingest-policies <path>` first."
        )
        raise typer.Exit(code=1)

    assessor = build_assessor(cfg, retriever=retriever)
    run_id = thread_id or uuid4().hex[:12]

    with CheckpointerHandle(cfg.database_url) as saver:
        graph = build_review_graph(retriever, assessor, checkpointer=saver)
        result = start_review(graph, contract_path, thread_id=run_id, max_revisions=max_revisions)

    interrupts = result.get("__interrupt__") or []
    if interrupts:
        payload = getattr(interrupts[0], "value", interrupts[0])
        flagged = payload.get("flagged_clauses", []) if isinstance(payload, dict) else []
        typer.echo(f"thread_id: {run_id}")
        typer.echo("status: awaiting_approval")
        typer.echo(f"flagged_clauses: {len(flagged)}")
        for item in flagged:
            typer.echo(f"  - {item['clause_id']} [{item['risk_level']}]: {item['summary']}")
        typer.echo(f"Next: crw approve {run_id} --reviewer \"Legal Reviewer\"")
        return

    report = result.get("report")
    typer.echo(f"thread_id: {run_id}")
    typer.echo("status: completed")
    if report is not None:
        typer.echo(f"overall_risk: {report.overall_risk.value}")
        typer.echo(f"summary: {report.executive_summary}")


@app.command("approve")
def approve(
    thread_id: str = typer.Argument(..., help="Paused review thread identifier to resume."),
    reviewer: str = typer.Option(..., "--reviewer", help="Name or role of the human reviewer."),
    approved: bool = typer.Option(
        True, "--approved/--rejected", help="Approve or reject the assessed findings."
    ),
    notes: str = typer.Option("", "--notes", help="Optional reviewer sign-off notes."),
    override: list[str] | None = typer.Option(
        None, "--override", help="Clause risk override formatted as CL-1=medium."
    ),
    provider: str | None = typer.Option(
        None, "--provider", help="LLM provider override (gemini, openai, ollama, mock)."
    ),
    persist_dir: Path | None = typer.Option(
        None, "--persist-dir", help="Override ChromaDB persistence directory."
    ),
    db_url: str | None = typer.Option(
        None, "--db-url", help="Override LangGraph checkpoint database URL."
    ),
) -> None:
    cfg = _resolve_settings(provider, persist_dir, db_url)
    overrides = _parse_overrides(override)
    retriever = HybridPolicyRetriever(persist_dir=cfg.chroma_persist_dir)
    assessor = build_assessor(cfg, retriever=retriever)

    decision = HumanReviewDecision(
        reviewer=reviewer,
        approved=approved,
        notes=notes,
        overridden_risk_levels=overrides,
    )

    with CheckpointerHandle(cfg.database_url) as saver:
        graph = build_review_graph(retriever, assessor, checkpointer=saver)
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot or not snapshot.values or not snapshot.next:
            typer.echo(f"No paused review found for thread_id '{thread_id}'.")
            raise typer.Exit(code=1)
        resumed = resume_review(graph, thread_id=thread_id, decision=decision)

    report = resumed.get("report")
    typer.echo(f"thread_id: {thread_id}")
    typer.echo("status: completed")
    if report is not None:
        typer.echo(f"overall_risk: {report.overall_risk.value}")
        typer.echo(f"requires_human_signoff: {report.requires_human_signoff}")
        typer.echo(f"summary: {report.executive_summary}")


if __name__ == "__main__":
    app()
