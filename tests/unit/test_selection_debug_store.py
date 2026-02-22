from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

import pytest

from app.modules.proxy.selection_debug import SelectionDecisionRecord, SelectionDecisionStore

pytestmark = pytest.mark.unit


def _record(index: int, *, outcome: Literal["selected", "no_available_account"] = "selected") -> SelectionDecisionRecord:
    return SelectionDecisionRecord(
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index),
        request_id=f"req-{index}",
        model="gpt-5.1",
        outcome=outcome,
        selected_account_id=f"acc-{index}" if outcome == "selected" else None,
        reason_code="selected_by_usage_rank" if outcome == "selected" else "no_available_accounts",
        candidate_count=3,
        eligible_count=2 if outcome == "selected" else 0,
        sticky_key_used=False,
        reallocate_sticky=False,
        prefer_earlier_reset_accounts=False,
        selected_primary_used_percent=10.0 if outcome == "selected" else None,
        selected_secondary_used_percent=20.0 if outcome == "selected" else None,
        selected_reset_at=1735689600 if outcome == "selected" else None,
        error_message=None if outcome == "selected" else "No available accounts",
    )


def test_store_lists_newest_first() -> None:
    store = SelectionDecisionStore(max_records=10)
    store.append(_record(1))
    store.append(_record(2))
    store.append(_record(3))

    records = store.list_recent(limit=10, outcome=None)

    assert [row.request_id for row in records] == ["req-3", "req-2", "req-1"]


def test_store_evicts_old_entries_after_capacity() -> None:
    store = SelectionDecisionStore(max_records=200)
    for index in range(205):
        store.append(_record(index))

    records = store.list_recent(limit=500, outcome=None)

    assert len(records) == 200
    assert records[0].request_id == "req-204"
    assert records[-1].request_id == "req-5"


def test_store_filters_by_outcome() -> None:
    store = SelectionDecisionStore(max_records=10)
    store.append(_record(1, outcome="selected"))
    store.append(_record(2, outcome="no_available_account"))
    store.append(_record(3, outcome="selected"))

    records = store.list_recent(limit=10, outcome="selected")

    assert [row.request_id for row in records] == ["req-3", "req-1"]
    assert all(row.outcome == "selected" for row in records)


def test_store_respects_limit() -> None:
    store = SelectionDecisionStore(max_records=10)
    for index in range(5):
        store.append(_record(index))

    records = store.list_recent(limit=2, outcome=None)

    assert len(records) == 2
    assert [row.request_id for row in records] == ["req-4", "req-3"]
