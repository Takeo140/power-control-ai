"""Structured JSONL audit logger with in-memory ring buffer."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

from .models import ControlDecision


class AuditLogger:
    """Records every control decision for post-incident review and compliance."""

    def __init__(
        self,
        log_path: str | Path | None = None,
        max_memory_records: int = 1000,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max_memory_records)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, decision: ControlDecision) -> None:
        entry = decision.to_dict()
        self._buffer.append(entry)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        items = list(self._buffer)
        return items[-limit:]

    def clear_memory(self) -> None:
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)
