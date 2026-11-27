from __future__ import annotations

import re
from pathlib import Path

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import TextNode
from pypdf import PdfReader

from contract_review.schemas import ClauseCategory, ContractClause

_TABLE_BLOCK_RE = re.compile(
    r"(^\|[^\n]+\|\r?\n\|[:\-\s|]+\|\r?\n(?:^\|[^\n]+\|\r?\n?)*)",
    flags=re.MULTILINE,
)
_POLICY_ID_RE = re.compile(r"\b(POL-[A-Z]+-\d+)\b")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", flags=re.MULTILINE)
_NUMBERED_HEADING_RE = re.compile(r"^#{1,3}\s+(\d+(?:\.\d+)*)\.\s+(.+?)\s*$")


def load_document_text(path: Path | str) -> str:
    doc_path = Path(path)
    if not doc_path.exists():
        raise FileNotFoundError(f"Document not found: {doc_path}")

    suffix = doc_path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        return doc_path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        reader = PdfReader(str(doc_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(text.strip() for text in pages if text.strip())
    raise ValueError(f"Unsupported document extension '{suffix}' for {doc_path}")


def _split_preserving_tables(text: str, max_chars: int = 1400) -> list[str]:
    """Split oversized prose sections without breaking contiguous Markdown pipe tables."""
    parts: list[str] = []
    cursor = 0
    for match in _TABLE_BLOCK_RE.finditer(text):
        before = text[cursor : match.start()].strip()
        if before:
            parts.extend(_chunk_prose(before, max_chars=max_chars))
        parts.append(match.group(1).strip())
        cursor = match.end()

    tail = text[cursor:].strip()
    if tail:
        parts.extend(_chunk_prose(tail, max_chars=max_chars))
    return [part for part in parts if part]


def _chunk_prose(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if current and current_len + len(para) + 2 > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += len(para) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _infer_section_title(node: TextNode) -> str:
    header_path = str(node.metadata.get("header_path", "") or "").strip("/")
    if header_path:
        return header_path.replace("/", " > ")
    heading_match = _HEADING_RE.search(node.get_content())
    if heading_match:
        return heading_match.group(2).strip()
    return "Document Root"


def _extract_policy_id(section: str, text: str, has_table: bool) -> str:
    heading_match = _POLICY_ID_RE.search(section)
    if heading_match:
        return heading_match.group(1)
    matches = list(dict.fromkeys(_POLICY_ID_RE.findall(text)))
    if len(matches) == 1:
        return matches[0]
    if has_table and len(matches) > 1:
        return "PLAYBOOK-MATRIX"
    return matches[0] if matches else "GENERAL"


def parse_policy_nodes(path: Path | str, max_prose_chars: int = 1400) -> list[TextNode]:
    doc_path = Path(path)
    raw_text = load_document_text(doc_path)
    parser = MarkdownNodeParser()
    base_nodes = parser.get_nodes_from_documents(
        [Document(text=raw_text, metadata={"source_path": str(doc_path)})]
    )

    result: list[TextNode] = []
    for base in base_nodes:
        section = _infer_section_title(base)
        text = base.get_content().strip()
        if not text:
            continue

        segments = _split_preserving_tables(text, max_chars=max_prose_chars)
        # Keep short section header + table together when splitting produced [heading_only, table]
        if (
            len(segments) == 2
            and _HEADING_RE.fullmatch(segments[0].strip()) is not None
            and _TABLE_BLOCK_RE.search(segments[1]) is not None
        ):
            segments = [f"{segments[0]}\n\n{segments[1]}"]

        for idx, segment in enumerate(segments):
            has_table = bool(_TABLE_BLOCK_RE.search(segment))
            policy_id = _extract_policy_id(section, segment, has_table)
            node = TextNode(
                text=segment,
                metadata={
                    "source_path": str(doc_path),
                    "section": section,
                    "policy_id": policy_id,
                    "has_table": has_table,
                    "chunk_index": idx,
                },
            )
            result.append(node)
    return result


def _infer_clause_category(title: str, body: str) -> ClauseCategory:
    combined = f"{title} {body}".lower()
    if any(k in combined for k in ("confidential", "non-disclosure", "residual knowledge")):
        return ClauseCategory.CONFIDENTIALITY
    if any(k in combined for k in ("limitation of liability", "aggregate liability", "consequential")):
        return ClauseCategory.LIABILITY
    if "indemnif" in combined:
        return ClauseCategory.INDEMNIFICATION
    if any(k in combined for k in ("subprocessor", "data processing", "privacy", "dpdp", "gdpr")):
        return ClauseCategory.DATA_PRIVACY
    if any(k in combined for k in ("ownership", "intellectual property", "feedback", "copyright")):
        return ClauseCategory.IP_OWNERSHIP
    if any(k in combined for k in ("auto-renewal", "non-renewal", "termination", "survival")):
        return ClauseCategory.TERMINATION
    if any(k in combined for k in ("governing law", "arbitration", "jurisdiction")):
        return ClauseCategory.GOVERNING_LAW
    if any(k in combined for k in ("fee", "sla", "uptime", "payment", "pricing")):
        return ClauseCategory.PAYMENT
    return ClauseCategory.OTHER


def extract_contract_clauses(path: Path | str) -> list[ContractClause]:
    doc_path = Path(path)
    raw_text = load_document_text(doc_path)

    clauses: list[ContractClause] = []
    current_ref: str | None = None
    current_title: str | None = None
    buffer: list[str] = []

    def flush_clause() -> None:
        if current_ref is None or current_title is None:
            return
        body = "\n".join(buffer).strip()
        if not body:
            return
        clauses.append(
            ContractClause(
                clause_id=f"CL-{current_ref}",
                section_ref=current_ref,
                title=current_title,
                category=_infer_clause_category(current_title, body),
                text=body,
            )
        )

    for line in raw_text.splitlines():
        match = _NUMBERED_HEADING_RE.match(line)
        if match:
            flush_clause()
            current_ref = match.group(1)
            current_title = match.group(2).strip()
            buffer = []
        elif current_ref is not None:
            buffer.append(line)

    flush_clause()
    if clauses:
        return clauses

    # Fallback to LlamaIndex Markdown nodes when a document uses unnumbered headings
    nodes = parse_policy_nodes(doc_path)
    return [
        ContractClause(
            clause_id=f"CL-{idx + 1}",
            section_ref=str(idx + 1),
            title=str(node.metadata.get("section", f"Section {idx + 1}")),
            category=_infer_clause_category(
                str(node.metadata.get("section", "")), node.get_content()
            ),
            text=node.get_content(),
        )
        for idx, node in enumerate(nodes)
    ]
