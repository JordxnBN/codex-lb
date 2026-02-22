import { get } from "@/lib/api-client";

import {
  SelectionDecisionListResponseSchema,
  type SelectionOutcome,
} from "@/features/proxy-debug/schemas";

const PROXY_DEBUG_PATH = "/api/proxy-debug";

export type GetProxySelectionsParams = {
  limit?: number;
  outcome?: SelectionOutcome;
};

export function getProxySelections(params: GetProxySelectionsParams = {}) {
  const query = new URLSearchParams();
  if (typeof params.limit === "number") {
    query.set("limit", String(params.limit));
  }
  if (params.outcome) {
    query.set("outcome", params.outcome);
  }
  const suffix = query.size > 0 ? `?${query.toString()}` : "";
  return get(`${PROXY_DEBUG_PATH}/selections${suffix}`, SelectionDecisionListResponseSchema);
}
