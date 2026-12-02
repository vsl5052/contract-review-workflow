from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from contract_review.api import create_app
from contract_review.cli import app as cli_app
from contract_review.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_FIXTURE = REPO_ROOT / "fixtures" / "policies" / "legal_review_playbook.md"
MSA_FIXTURE = REPO_ROOT / "fixtures" / "contracts" / "sample_vendor_msa.md"


def _make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="mock",
        chroma_persist_dir=str(tmp_path / "chroma"),
        database_url=f"sqlite:///{(tmp_path / 'checkpoints.db').as_posix()}",
    )


def test_health_and_policy_ingest(tmp_path: Path) -> None:
    app = create_app(settings=_make_test_settings(tmp_path))
    with TestClient(app) as client:
        health_before = client.get("/health")
        assert health_before.status_code == 200
        assert health_before.json() == {
            "status": "ok",
            "llm_provider": "mock",
            "indexed_policies": 0,
        }

        ingest_resp = client.post("/ingest", json={"policy_path": str(POLICY_FIXTURE)})
        assert ingest_resp.status_code == 200
        payload = ingest_resp.json()
        assert payload["indexed_nodes"] > 0
        assert payload["total_indexed"] == payload["indexed_nodes"]

        health_after = client.get("/health")
        assert health_after.status_code == 200
        assert health_after.json()["indexed_policies"] == payload["indexed_nodes"]


def test_review_pause_and_approve_roundtrip(tmp_path: Path) -> None:
    app = create_app(settings=_make_test_settings(tmp_path))
    with TestClient(app) as client:
        ingest_resp = client.post("/ingest", json={"policy_path": str(POLICY_FIXTURE)})
        assert ingest_resp.status_code == 200

        start_resp = client.post(
            "/reviews",
            json={"contract_path": str(MSA_FIXTURE), "thread_id": "api-msa-1"},
        )
        assert start_resp.status_code == 200
        started = start_resp.json()
        assert started["thread_id"] == "api-msa-1"
        assert started["status"] == "awaiting_approval"
        assert started["interrupt"] is not None
        assert len(started["interrupt"]["flagged_clauses"]) >= 1
        assert started["report"] is None

        approve_resp = client.post(
            "/reviews/api-msa-1/approve",
            json={
                "reviewer": "General Counsel",
                "approved": True,
                "notes": "Auto-renewal cap verified.",
                "overridden_risk_levels": {"CL-2": "medium"},
            },
        )
        assert approve_resp.status_code == 200
        completed = approve_resp.json()
        assert completed["status"] == "completed"
        report = completed["report"]
        assert report is not None
        assert report["requires_human_signoff"] is False
        cl2 = next(item for item in report["findings"] if item["clause_id"] == "CL-2")
        assert cl2["risk_level"] == "medium"


def test_approve_unknown_thread_returns_404(tmp_path: Path) -> None:
    app = create_app(settings=_make_test_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.post(
            "/reviews/missing-thread/approve",
            json={"reviewer": "Counsel", "approved": True},
        )
        assert resp.status_code == 404


def test_cli_ingest_review_and_approve_roundtrip(tmp_path: Path) -> None:
    runner = CliRunner()
    chroma_dir = str(tmp_path / "cli_chroma")
    db_url = f"sqlite:///{(tmp_path / 'cli_checkpoints.db').as_posix()}"

    ingest_res = runner.invoke(
        cli_app,
        ["ingest-policies", str(POLICY_FIXTURE), "--persist-dir", chroma_dir],
    )
    assert ingest_res.exit_code == 0, ingest_res.stdout

    review_res = runner.invoke(
        cli_app,
        [
            "review",
            str(MSA_FIXTURE),
            "--thread-id",
            "cli-run-1",
            "--provider",
            "mock",
            "--persist-dir",
            chroma_dir,
            "--db-url",
            db_url,
        ],
    )
    assert review_res.exit_code == 0, review_res.stdout
    assert "thread_id: cli-run-1" in review_res.stdout
    assert "status: awaiting_approval" in review_res.stdout

    approve_res = runner.invoke(
        cli_app,
        [
            "approve",
            "cli-run-1",
            "--reviewer",
            "Ops Counsel",
            "--override",
            "CL-2=medium",
            "--provider",
            "mock",
            "--persist-dir",
            chroma_dir,
            "--db-url",
            db_url,
        ],
    )
    assert approve_res.exit_code == 0, approve_res.stdout
    assert "status: completed" in approve_res.stdout
    assert "requires_human_signoff: False" in approve_res.stdout
