from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from contract_review.api import create_app
from contract_review.cli import app as cli_app
from contract_review.config import Settings
from contract_review.llm import DeterministicMockAssessor

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_FIXTURE = REPO_ROOT / "fixtures" / "policies" / "legal_review_playbook.md"
NDA_FIXTURE = REPO_ROOT / "fixtures" / "contracts" / "sample_mutual_nda.md"
MSA_FIXTURE = REPO_ROOT / "fixtures" / "contracts" / "sample_vendor_msa.md"


def _settings(tmp_path: Path, name: str = "e2e") -> Settings:
    return Settings(
        llm_provider="mock",
        chroma_persist_dir=str(tmp_path / f"{name}_chroma"),
        database_url=f"sqlite:///{(tmp_path / f'{name}.db').as_posix()}",
    )


def test_inline_policy_and_contract_rejection_flow(tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path, "inline"))
    policy_text = POLICY_FIXTURE.read_text(encoding="utf-8")
    nda_text = NDA_FIXTURE.read_text(encoding="utf-8")

    with TestClient(app) as client:
        ingest_resp = client.post(
            "/ingest",
            json={"policy_text": policy_text, "source_name": "inline_playbook.md"},
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["indexed_nodes"] > 0

        start_resp = client.post(
            "/reviews",
            json={
                "contract_text": nda_text,
                "document_name": "mutual_nda.md",
                "thread_id": "e2e-nda-reject",
            },
        )
        assert start_resp.status_code == 200
        started = start_resp.json()
        assert started["status"] == "awaiting_approval"
        assert len(started["interrupt"]["flagged_clauses"]) >= 1

        reject_resp = client.post(
            "/reviews/e2e-nda-reject/approve",
            json={
                "reviewer": "Legal Lead",
                "approved": False,
                "notes": "Needs redlines before sign-off.",
            },
        )
        assert reject_resp.status_code == 200
        completed = reject_resp.json()
        assert completed["status"] == "completed"
        assert completed["report"]["requires_human_signoff"] is True


def test_max_revision_loop_cutoff_via_api(tmp_path: Path) -> None:
    assessor = DeterministicMockAssessor(simulate_missing_citation_first_pass=True)
    app = create_app(settings=_settings(tmp_path, "cutoff"), assessor=assessor)

    with TestClient(app) as client:
        assert client.post("/ingest", json={"policy_path": str(POLICY_FIXTURE)}).status_code == 200
        resp = client.post(
            "/reviews",
            json={
                "contract_path": str(MSA_FIXTURE),
                "thread_id": "e2e-cutoff",
                "max_revisions": 0,
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["status"] == "awaiting_approval"
        assert payload["interrupt"]["revision_count"] == 0


def test_multi_contract_thread_isolation(tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path, "multi"))

    with TestClient(app) as client:
        assert client.post("/ingest", json={"policy_path": str(POLICY_FIXTURE)}).status_code == 200

        nda_start = client.post(
            "/reviews",
            json={"contract_path": str(NDA_FIXTURE), "thread_id": "thread-nda"},
        )
        msa_start = client.post(
            "/reviews",
            json={"contract_path": str(MSA_FIXTURE), "thread_id": "thread-msa"},
        )
        assert nda_start.json()["status"] == "awaiting_approval"
        assert msa_start.json()["status"] == "awaiting_approval"

        nda_done = client.post(
            "/reviews/thread-nda/approve",
            json={"reviewer": "Counsel A", "approved": True},
        )
        assert nda_done.status_code == 200
        assert nda_done.json()["status"] == "completed"

        msa_done = client.post(
            "/reviews/thread-msa/approve",
            json={"reviewer": "Counsel B", "approved": True},
        )
        assert msa_done.status_code == 200
        msa_payload = msa_done.json()
        assert msa_payload["status"] == "completed"
        assert msa_payload["report"]["document_name"] == "sample_vendor_msa.md"


def test_missing_paths_return_404_and_cli_rejects_bad_override(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, "errors")
    app = create_app(settings=cfg)

    with TestClient(app) as client:
        bad_policy = client.post(
            "/ingest", json={"policy_path": str(tmp_path / "missing_policy.md")}
        )
        assert bad_policy.status_code == 404

        bad_contract = client.post(
            "/reviews", json={"contract_path": str(tmp_path / "missing_contract.md")}
        )
        assert bad_contract.status_code == 404

    runner = CliRunner()
    bad_cli = runner.invoke(
        cli_app,
        [
            "approve",
            "missing-thread",
            "--reviewer",
            "Counsel",
            "--override",
            "BADFORMAT",
            "--provider",
            "mock",
            "--persist-dir",
            cfg.chroma_persist_dir,
            "--db-url",
            cfg.database_url,
        ],
    )
    assert bad_cli.exit_code != 0
