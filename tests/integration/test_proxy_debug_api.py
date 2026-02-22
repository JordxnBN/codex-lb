from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from typing import Literal

import pytest

import app.modules.proxy.service as proxy_module
from app.core.auth import generate_unique_account_id
from app.core.openai.models import OpenAIResponsePayload
from app.modules.proxy.selection_debug import SelectionDecisionRecord, get_selection_decision_store

pytestmark = pytest.mark.integration


def _encode_jwt(payload: dict[str, object]) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    body = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    return f"header.{body}.sig"


def _make_auth_json(account_id: str, email: str) -> dict[str, object]:
    payload = {
        "email": email,
        "chatgpt_account_id": account_id,
        "https://api.openai.com/auth": {"chatgpt_plan_type": "plus"},
    }
    return {
        "tokens": {
            "idToken": _encode_jwt(payload),
            "accessToken": "access-token",
            "refreshToken": "refresh-token",
            "accountId": account_id,
        },
    }


def _record(
    request_id: str,
    *,
    outcome: Literal["selected", "no_available_account"],
    selected_account_id: str | None,
    reason_code: str,
) -> SelectionDecisionRecord:
    return SelectionDecisionRecord(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        request_id=request_id,
        model="gpt-5.1",
        outcome=outcome,
        selected_account_id=selected_account_id,
        reason_code=reason_code,
        candidate_count=3,
        eligible_count=2 if outcome == "selected" else 0,
        sticky_key_used=False,
        reallocate_sticky=False,
        prefer_earlier_reset_accounts=False,
        selected_primary_used_percent=12.5 if outcome == "selected" else None,
        selected_secondary_used_percent=42.0 if outcome == "selected" else None,
        selected_reset_at=1_735_689_600 if outcome == "selected" else None,
        error_message=None if outcome == "selected" else "No available accounts",
    )


@pytest.mark.asyncio
async def test_proxy_debug_endpoint_requires_dashboard_auth_when_enabled(async_client):
    store = get_selection_decision_store()
    store.clear()

    setup = await async_client.post("/api/dashboard-auth/password/setup", json={"password": "password123"})
    assert setup.status_code == 200

    await async_client.post("/api/dashboard-auth/logout", json={})
    blocked = await async_client.get("/api/proxy-debug/selections")

    assert blocked.status_code == 401
    assert blocked.json()["error"]["code"] == "authentication_required"


@pytest.mark.asyncio
async def test_proxy_debug_endpoint_returns_expected_schema(async_client):
    store = get_selection_decision_store()
    store.clear()
    store.append(
        _record(
            "req-schema",
            outcome="selected",
            selected_account_id="acc-debug",
            reason_code="selected_by_usage_rank",
        )
    )

    response = await async_client.get("/api/proxy-debug/selections?limit=10")

    assert response.status_code == 200
    payload = response.json()
    assert "selections" in payload
    assert len(payload["selections"]) == 1
    item = payload["selections"][0]
    assert item["requestId"] == "req-schema"
    assert item["outcome"] == "selected"
    assert item["selectedAccountId"] == "acc-debug"
    assert item["reasonCode"] == "selected_by_usage_rank"
    assert "timestamp" in item


@pytest.mark.asyncio
async def test_proxy_debug_endpoint_applies_limit_and_outcome_filters(async_client):
    store = get_selection_decision_store()
    store.clear()
    store.append(
        _record(
            "req-selected-old",
            outcome="selected",
            selected_account_id="acc-a",
            reason_code="selected_by_usage_rank",
        )
    )
    store.append(
        _record(
            "req-no-account",
            outcome="no_available_account",
            selected_account_id=None,
            reason_code="no_available_accounts",
        )
    )
    store.append(
        _record(
            "req-selected-new",
            outcome="selected",
            selected_account_id="acc-b",
            reason_code="selected_with_sticky_reallocate",
        )
    )

    response = await async_client.get("/api/proxy-debug/selections?outcome=selected&limit=1")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["selections"]) == 1
    assert payload["selections"][0]["requestId"] == "req-selected-new"
    assert payload["selections"][0]["outcome"] == "selected"


@pytest.mark.asyncio
async def test_compact_request_writes_selection_debug_record(async_client, monkeypatch):
    store = get_selection_decision_store()
    store.clear()

    email = "debug-record@example.com"
    raw_account_id = "acc_debug_record"
    auth_json = _make_auth_json(raw_account_id, email)
    files = {"auth_json": ("auth.json", json.dumps(auth_json), "application/json")}
    imported = await async_client.post("/api/accounts/import", files=files)
    assert imported.status_code == 200

    expected_account_id = generate_unique_account_id(raw_account_id, email)

    async def fake_compact(payload, headers, access_token, account_id):
        return OpenAIResponsePayload.model_validate({"output": []})

    monkeypatch.setattr(proxy_module, "core_compact_responses", fake_compact)

    payload = {"model": "gpt-5.1", "instructions": "hi", "input": []}
    compact_response = await async_client.post("/backend-api/codex/responses/compact", json=payload)
    assert compact_response.status_code == 200
    response_request_id = compact_response.headers.get("x-request-id")

    debug_response = await async_client.get("/api/proxy-debug/selections?outcome=selected&limit=50")
    assert debug_response.status_code == 200
    selections = debug_response.json()["selections"]
    assert any(
        item["selectedAccountId"] == expected_account_id
        and item["model"] == "gpt-5.1"
        and item["outcome"] == "selected"
        and item["requestId"] == response_request_id
        for item in selections
    )
