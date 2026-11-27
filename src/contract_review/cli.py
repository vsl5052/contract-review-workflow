from __future__ import annotations

from pathlib import Path

import typer

from contract_review.config import get_settings
from contract_review.parsing import parse_policy_nodes
from contract_review.retrieval import HybridPolicyRetriever

app = typer.Typer(
    help="CLI tools for ingesting legal playbooks and querying contract compliance policies."
)

_SUPPORTED_EXTS = {".md", ".markdown", ".txt", ".pdf"}


def _collect_policy_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS
        )
    raise typer.BadParameter(f"Path does not exist: {target}")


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


if __name__ == "__main__":
    app()
