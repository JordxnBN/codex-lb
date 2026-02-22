from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

import pytest

from app.modules.proxy.load_balancer import AccountSelection, SelectionDebugData
from app.modules.proxy.repo_bundle import ProxyRepositories
from app.modules.proxy.selection_debug import get_selection_decision_store
from app.modules.proxy.service import ProxyService

pytestmark = pytest.mark.unit


@asynccontextmanager
async def _repo_factory() -> AsyncIterator[ProxyRepositories]:
    yield cast(ProxyRepositories, object())


def _selection() -> AccountSelection:
    return AccountSelection(
        account=None,
        error_message="No available accounts",
        debug=SelectionDebugData(
            model="gpt-5.1",
            outcome="no_available_account",
            selected_account_id=None,
            reason_code="no_available_accounts",
            candidate_count=2,
            eligible_count=0,
            sticky_key_used=False,
            reallocate_sticky=False,
            prefer_earlier_reset_accounts=False,
            selected_primary_used_percent=None,
            selected_secondary_used_percent=None,
            selected_reset_at=None,
            error_message="No available accounts",
        ),
    )


def test_selection_decision_logging_disabled_still_records(monkeypatch, caplog):
    class Settings:
        log_proxy_selection_decisions = False

    monkeypatch.setattr("app.modules.proxy.service.get_settings", lambda: Settings())
    store = get_selection_decision_store()
    store.clear()
    service = ProxyService(_repo_factory)

    caplog.set_level(logging.INFO, logger="app.modules.proxy.service")
    service._record_selection_decision(selection=_selection(), request_id="req-disabled")

    records = store.list_recent(limit=10, outcome=None)
    assert records
    assert records[0].request_id == "req-disabled"
    assert "proxy_selection_decision" not in caplog.text


def test_selection_decision_logging_enabled_emits_log(monkeypatch, caplog):
    class Settings:
        log_proxy_selection_decisions = True

    monkeypatch.setattr("app.modules.proxy.service.get_settings", lambda: Settings())
    store = get_selection_decision_store()
    store.clear()
    service = ProxyService(_repo_factory)

    caplog.set_level(logging.INFO, logger="app.modules.proxy.service")
    service._record_selection_decision(selection=_selection(), request_id="req-enabled")

    records = store.list_recent(limit=10, outcome=None)
    assert records
    assert records[0].request_id == "req-enabled"
    assert "proxy_selection_decision" in caplog.text
