from __future__ import annotations

import sqlite3
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any


class CheckpointerHandle(AbstractContextManager[Any]):
    """Manages SqliteSaver (or optional PostgresSaver) connections with clean teardown."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._conn: sqlite3.Connection | None = None
        self._inner_cm: Any = None
        self.saver: Any = None

    def __enter__(self) -> Any:
        url = self.database_url.strip()
        if url.startswith("sqlite:///"):
            from langgraph.checkpoint.sqlite import SqliteSaver

            raw_path = url[len("sqlite:///") :]
            if raw_path == ":memory:":
                db_target = ":memory:"
            else:
                db_path = Path(raw_path)
                db_path.parent.mkdir(parents=True, exist_ok=True)
                db_target = str(db_path)

            # LangGraph nodes may execute across worker threads during graph runs.
            self._conn = sqlite3.connect(db_target, check_same_thread=False)
            self.saver = SqliteSaver(self._conn)
            self.saver.setup()
            return self.saver

        if url.startswith(("postgresql://", "postgres://")):
            try:
                from langgraph.checkpoint.postgres import PostgresSaver
            except ImportError as exc:
                raise RuntimeError(
                    "PostgreSQL checkpointing requires optional dependencies: `uv sync --extra postgres`."
                ) from exc

            self._inner_cm = PostgresSaver.from_conn_string(url)
            self.saver = self._inner_cm.__enter__()
            self.saver.setup()
            return self.saver

        raise ValueError(f"Unsupported DATABASE_URL scheme for LangGraph checkpointer: {url}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._inner_cm is not None:
            self._inner_cm.__exit__(exc_type, exc, tb)
            self._inner_cm = None
        if self._conn is not None:
            self._conn.close()
            self._conn = None
