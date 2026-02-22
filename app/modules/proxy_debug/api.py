from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query

from app.core.auth.dependencies import set_dashboard_error_format, validate_dashboard_session
from app.modules.proxy.selection_debug import SelectionDecisionRecord, get_selection_decision_store
from app.modules.proxy_debug.schemas import SelectionDecisionItem, SelectionDecisionListResponse

router = APIRouter(
    prefix="/api/proxy-debug",
    tags=["dashboard"],
    dependencies=[Depends(validate_dashboard_session), Depends(set_dashboard_error_format)],
)


@router.get("/selections", response_model=SelectionDecisionListResponse)
async def list_selection_decisions(
    limit: int = Query(default=50, ge=1, le=200),
    outcome: Literal["selected", "no_available_account"] | None = Query(default=None),
) -> SelectionDecisionListResponse:
    records = get_selection_decision_store().list_recent(limit=limit, outcome=outcome)
    return SelectionDecisionListResponse(selections=[_to_schema(record) for record in records])


def _to_schema(record: SelectionDecisionRecord) -> SelectionDecisionItem:
    return SelectionDecisionItem(
        timestamp=record.timestamp,
        request_id=record.request_id,
        model=record.model,
        outcome=record.outcome,
        selected_account_id=record.selected_account_id,
        reason_code=record.reason_code,
        candidate_count=record.candidate_count,
        eligible_count=record.eligible_count,
        sticky_key_used=record.sticky_key_used,
        reallocate_sticky=record.reallocate_sticky,
        prefer_earlier_reset_accounts=record.prefer_earlier_reset_accounts,
        selected_primary_used_percent=record.selected_primary_used_percent,
        selected_secondary_used_percent=record.selected_secondary_used_percent,
        selected_reset_at=record.selected_reset_at,
        error_message=record.error_message,
    )
