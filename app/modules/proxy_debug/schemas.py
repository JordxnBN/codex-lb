from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from app.modules.shared.schemas import DashboardModel


class SelectionDecisionItem(DashboardModel):
    timestamp: datetime
    request_id: str | None = None
    model: str | None = None
    outcome: Literal["selected", "no_available_account"]
    selected_account_id: str | None = None
    reason_code: str
    candidate_count: int
    eligible_count: int
    sticky_key_used: bool
    reallocate_sticky: bool
    prefer_earlier_reset_accounts: bool
    selected_primary_used_percent: float | None = None
    selected_secondary_used_percent: float | None = None
    selected_reset_at: int | None = None
    error_message: str | None = None


class SelectionDecisionListResponse(DashboardModel):
    selections: list[SelectionDecisionItem] = Field(default_factory=list)
