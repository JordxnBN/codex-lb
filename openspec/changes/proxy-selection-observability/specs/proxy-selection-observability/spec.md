## ADDED Requirements

### Requirement: Capture selection decisions for every account selection attempt
The service MUST capture one typed decision record for each account selection attempt in both compact and streaming proxy flows. The record MUST include outcome, reason code, candidate/eligible counts, sticky flags, selected account ID (if any), selected usage metrics (if any), and an optional error message for no-account outcomes.

#### Scenario: Selected account decision is captured
- **WHEN** a request performs account selection and an account is selected
- **THEN** one decision record is captured with `outcome="selected"` and `selected_account_id`

#### Scenario: No-account decision is captured
- **WHEN** a request performs account selection and no account is available
- **THEN** one decision record is captured with `outcome="no_available_account"` and an error message

### Requirement: Expose recent selection decisions via dashboard-auth endpoint
The system MUST expose `GET /api/proxy-debug/selections` as a read-only dashboard endpoint protected by dashboard session authentication dependencies. The endpoint MUST return newest-first records and support `limit` (default 50, min 1, max 200) and optional `outcome` filtering.

#### Scenario: Authenticated dashboard request
- **WHEN** dashboard auth is satisfied and the endpoint is called
- **THEN** the endpoint returns a JSON payload of selection records in newest-first order

#### Scenario: Auth required when dashboard protection is enabled
- **WHEN** dashboard auth is required and request has no valid dashboard session
- **THEN** the endpoint returns dashboard-formatted authentication error response

### Requirement: Decision logging must be optional and configuration-gated
The system MUST emit a structured log line per captured decision only when `CODEX_LB_LOG_PROXY_SELECTION_DECISIONS=true`. When the flag is `false`, decision records MUST still be stored for endpoint retrieval but MUST NOT emit selection decision logs.

#### Scenario: Logging disabled
- **WHEN** `CODEX_LB_LOG_PROXY_SELECTION_DECISIONS=false`
- **THEN** decision capture occurs without structured selection log emission

#### Scenario: Logging enabled
- **WHEN** `CODEX_LB_LOG_PROXY_SELECTION_DECISIONS=true`
- **THEN** each captured decision emits one structured log line with decision metadata

### Requirement: Decision payloads must avoid sensitive identity fields
Selection observability payloads and structured logs MUST NOT include account email, tokens, or raw credentials. The selected account MAY be identified only by internal account ID.

#### Scenario: Decision payload privacy
- **WHEN** decision records are returned by the debug endpoint
- **THEN** records include `selected_account_id` but do not include email/token fields
