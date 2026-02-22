from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from threading import Lock
from typing import Literal

SelectionOutcome = Literal["selected", "no_available_account"]


@dataclass(frozen=True, slots=True)
class SelectionDecisionRecord:
    timestamp: datetime
    request_id: str | None
    model: str | None
    outcome: SelectionOutcome
    selected_account_id: str | None
    reason_code: str
    candidate_count: int
    eligible_count: int
    sticky_key_used: bool
    reallocate_sticky: bool
    prefer_earlier_reset_accounts: bool
    selected_primary_used_percent: float | None
    selected_secondary_used_percent: float | None
    selected_reset_at: int | None
    error_message: str | None


class SelectionDecisionStore:
    def __init__(self, *, max_records: int = 200) -> None:
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        self._records: deque[SelectionDecisionRecord] = deque(maxlen=max_records)
        self._lock = Lock()

    def append(self, record: SelectionDecisionRecord) -> None:
        with self._lock:
            self._records.append(record)

    def list_recent(
        self,
        *,
        limit: int,
        outcome: SelectionOutcome | None,
    ) -> list[SelectionDecisionRecord]:
        if limit <= 0:
            return []
        matches: list[SelectionDecisionRecord] = []
        with self._lock:
            for record in reversed(self._records):
                if outcome is not None and record.outcome != outcome:
                    continue
                matches.append(record)
                if len(matches) >= limit:
                    break
        return matches

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


_selection_decision_store = SelectionDecisionStore()


def get_selection_decision_store() -> SelectionDecisionStore:
    return _selection_decision_store
