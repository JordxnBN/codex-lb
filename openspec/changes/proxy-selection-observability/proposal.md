## Why

It is currently difficult to explain why the load balancer selected a specific account (or why no account was selected) when debugging proxy behavior.
Without decision-level visibility, troubleshooting sticky-session behavior, quota gating, and usage-priority ordering requires ad-hoc log instrumentation.

## What Changes

- Add typed in-memory capture of recent account-selection decisions (ring buffer, max 200).
- Add a dashboard-auth-protected debug endpoint:
  - `GET /api/proxy-debug/selections`
  - Supports `limit` and `outcome` filtering.
- Add optional structured logging for selection decisions, controlled by:
  - `CODEX_LB_LOG_PROXY_SELECTION_DECISIONS` (default `false`).
- Ensure payload/log privacy by exposing only internal account IDs (no email/token fields).

## Capabilities

### Added Capabilities

- `proxy-selection-observability`: Selection decision tracing for load-balancer outcomes via dashboard endpoint and optional structured logs.

## Impact

- **Code**:
  - `app/modules/proxy/load_balancer.py`
  - `app/modules/proxy/service.py`
  - `app/modules/proxy/selection_debug.py`
  - `app/modules/proxy_debug/api.py`
  - `app/modules/proxy_debug/schemas.py`
  - `app/core/config/settings.py`
  - `app/main.py`
- **Tests**:
  - `tests/unit/test_selection_debug_store.py`
  - `tests/unit/test_load_balancer_selection_debug.py`
  - `tests/integration/test_proxy_debug_api.py`
- **API Contract**:
  - Adds read-only dashboard endpoint for recent selection decisions.
