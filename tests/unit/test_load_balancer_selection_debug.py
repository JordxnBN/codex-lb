from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import pytest

from app.core.crypto import TokenEncryptor
from app.db.models import Account, AccountStatus, UsageHistory
from app.modules.proxy.load_balancer import LoadBalancer
from app.modules.proxy.repo_bundle import ProxyRepositories

pytestmark = pytest.mark.unit


def _make_account(account_id: str) -> Account:
    encryptor = TokenEncryptor()
    return Account(
        id=account_id,
        chatgpt_account_id=f"workspace-{account_id}",
        email=f"{account_id}@example.com",
        plan_type="plus",
        access_token_encrypted=encryptor.encrypt("access"),
        refresh_token_encrypted=encryptor.encrypt("refresh"),
        id_token_encrypted=encryptor.encrypt("id"),
        last_refresh=datetime.now(tz=timezone.utc),
        status=AccountStatus.ACTIVE,
        deactivation_reason=None,
        reset_at=1_735_689_600,
    )


class _StubAccountsRepository:
    def __init__(self, accounts: list[Account]) -> None:
        self._accounts = accounts
        self.status_updates: list[dict[str, Any]] = []

    async def list_accounts(self) -> list[Account]:
        return list(self._accounts)

    async def update_status(
        self,
        account_id: str,
        status: AccountStatus,
        deactivation_reason: str | None = None,
        reset_at: int | None = None,
    ) -> bool:
        self.status_updates.append(
            {
                "account_id": account_id,
                "status": status,
                "deactivation_reason": deactivation_reason,
                "reset_at": reset_at,
            }
        )
        return True


class _StubUsageRepository:
    def __init__(
        self,
        *,
        primary: dict[str, UsageHistory],
        secondary: dict[str, UsageHistory],
    ) -> None:
        self._primary = primary
        self._secondary = secondary

    async def latest_by_account(self, window: str | None = None) -> dict[str, UsageHistory]:
        if window == "secondary":
            return self._secondary
        return self._primary


class _StubStickySessionsRepository:
    def __init__(self, *, existing: str | None = None) -> None:
        self._existing = existing
        self.upsert_calls: list[tuple[str, str]] = []
        self.delete_calls: list[str] = []

    async def get_account_id(self, key: str) -> str | None:
        return self._existing

    async def upsert(self, key: str, account_id: str) -> None:
        self.upsert_calls.append((key, account_id))

    async def delete(self, key: str) -> None:
        self.delete_calls.append(key)


def _usage_entry(*, account_id: str, window: str, used_percent: float, reset_at: int) -> UsageHistory:
    return UsageHistory(
        id=1 if window == "primary" else 2,
        account_id=account_id,
        recorded_at=datetime.now(tz=timezone.utc),
        window=window,
        used_percent=used_percent,
        reset_at=reset_at,
        window_minutes=300 if window == "primary" else 10_080,
    )


def _repo_factory(
    *,
    accounts: list[Account],
    primary: dict[str, UsageHistory],
    secondary: dict[str, UsageHistory],
    sticky_repo: _StubStickySessionsRepository | None = None,
):
    accounts_repo = _StubAccountsRepository(accounts)
    usage_repo = _StubUsageRepository(primary=primary, secondary=secondary)
    sticky = sticky_repo or _StubStickySessionsRepository()

    @asynccontextmanager
    async def factory() -> AsyncIterator[ProxyRepositories]:
        yield ProxyRepositories(
            accounts=accounts_repo,  # type: ignore[arg-type]
            usage=usage_repo,  # type: ignore[arg-type]
            request_logs=object(),  # type: ignore[arg-type]
            sticky_sessions=sticky,  # type: ignore[arg-type]
            api_keys=object(),  # type: ignore[arg-type]
        )

    return factory, sticky


@pytest.mark.asyncio
async def test_selection_debug_selected_includes_account_and_usage(monkeypatch) -> None:
    async def stub_refresh_accounts(self, accounts: list[Account], latest_usage: dict[str, UsageHistory]) -> bool:
        return False

    monkeypatch.setattr(
        "app.modules.proxy.load_balancer.UsageUpdater.refresh_accounts",
        stub_refresh_accounts,
    )

    account = _make_account("acc-selected-debug")
    primary = {account.id: _usage_entry(account_id=account.id, window="primary", used_percent=25.0, reset_at=1_735_689_600)}
    secondary = {
        account.id: _usage_entry(account_id=account.id, window="secondary", used_percent=40.0, reset_at=1_735_776_000)
    }
    repo_factory, _ = _repo_factory(accounts=[account], primary=primary, secondary=secondary)
    balancer = LoadBalancer(repo_factory)

    selection = await balancer.select_account(model="gpt-5.1")

    assert selection.account is not None
    assert selection.debug.outcome == "selected"
    assert selection.debug.reason_code == "selected_by_usage_rank"
    assert selection.debug.selected_account_id == account.id
    assert selection.debug.selected_primary_used_percent == 25.0
    assert selection.debug.selected_secondary_used_percent == 40.0
    assert selection.debug.selected_reset_at == 1_735_689_600
    assert selection.debug.error_message is None


@pytest.mark.asyncio
async def test_selection_debug_no_available_contains_reason_and_message(monkeypatch) -> None:
    async def stub_refresh_accounts(self, accounts: list[Account], latest_usage: dict[str, UsageHistory]) -> bool:
        return False

    monkeypatch.setattr(
        "app.modules.proxy.load_balancer.UsageUpdater.refresh_accounts",
        stub_refresh_accounts,
    )
    repo_factory, _ = _repo_factory(accounts=[], primary={}, secondary={})
    balancer = LoadBalancer(repo_factory)

    selection = await balancer.select_account()

    assert selection.account is None
    assert selection.error_message == "No available accounts"
    assert selection.debug.outcome == "no_available_account"
    assert selection.debug.reason_code == "no_available_accounts"
    assert selection.debug.error_message == "No available accounts"


@pytest.mark.asyncio
async def test_selection_debug_sticky_flags_reflect_reallocation(monkeypatch) -> None:
    async def stub_refresh_accounts(self, accounts: list[Account], latest_usage: dict[str, UsageHistory]) -> bool:
        return False

    monkeypatch.setattr(
        "app.modules.proxy.load_balancer.UsageUpdater.refresh_accounts",
        stub_refresh_accounts,
    )
    account = _make_account("acc-sticky")
    primary = {account.id: _usage_entry(account_id=account.id, window="primary", used_percent=5.0, reset_at=1_735_689_600)}
    secondary = {account.id: _usage_entry(account_id=account.id, window="secondary", used_percent=5.0, reset_at=1_735_776_000)}
    sticky_repo = _StubStickySessionsRepository()
    repo_factory, sticky = _repo_factory(accounts=[account], primary=primary, secondary=secondary, sticky_repo=sticky_repo)
    balancer = LoadBalancer(repo_factory)

    selection = await balancer.select_account(sticky_key="thread-1", reallocate_sticky=True)

    assert selection.account is not None
    assert selection.debug.sticky_key_used is True
    assert selection.debug.reallocate_sticky is True
    assert selection.debug.reason_code == "selected_with_sticky_reallocate"
    assert sticky.upsert_calls == [("thread-1", account.id)]
