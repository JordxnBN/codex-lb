## 1. Selection Decision Capture

- [x] 1.1 Add typed selection decision record/store with in-memory ring buffer (max 200)
- [x] 1.2 Capture selection debug metadata in load-balancer outputs for selected and no-account outcomes
- [x] 1.3 Record one decision per selection attempt in proxy compact and streaming paths

## 2. Debug API

- [x] 2.1 Add dashboard-auth-protected endpoint `GET /api/proxy-debug/selections`
- [x] 2.2 Add typed response schemas and support `limit` (1..200) + `outcome` filters
- [x] 2.3 Register the new router in app startup

## 3. Logging + Config

- [x] 3.1 Add optional structured decision log emission behind `CODEX_LB_LOG_PROXY_SELECTION_DECISIONS`
- [x] 3.2 Add settings/env wiring with default disabled

## 4. Tests

- [x] 4.1 Add unit tests for store ordering, eviction, filtering, and limit behavior
- [x] 4.2 Add unit tests for load-balancer debug mapping and sticky decision metadata
- [x] 4.3 Add integration tests for endpoint auth, response shape, filters, and real selection capture

## 5. Spec Validation

- [ ] 5.1 Run `openspec validate --specs` (OpenSpec CLI unavailable in current environment)
