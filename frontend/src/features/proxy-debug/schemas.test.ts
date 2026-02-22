import { describe, expect, it } from "vitest";

import {
  SelectionDecisionItemSchema,
  SelectionDecisionListResponseSchema,
  SelectionOutcomeSchema,
} from "@/features/proxy-debug/schemas";

const ISO = "2026-01-01T00:00:00+00:00";

describe("SelectionDecisionItemSchema", () => {
  it("parses valid payload with nullable fields", () => {
    const parsed = SelectionDecisionItemSchema.parse({
      timestamp: ISO,
      requestId: "req_1",
      model: "gpt-5.1",
      outcome: "selected",
      selectedAccountId: "acc_1",
      reasonCode: "selected_by_usage_rank",
      candidateCount: 3,
      eligibleCount: 2,
      stickyKeyUsed: true,
      reallocateSticky: false,
      preferEarlierResetAccounts: false,
      selectedPrimaryUsedPercent: 23.4,
      selectedSecondaryUsedPercent: null,
      selectedResetAt: 1_767_232_800,
      errorMessage: null,
    });

    expect(parsed.outcome).toBe("selected");
    expect(parsed.selectedSecondaryUsedPercent).toBeNull();
  });

  it("rejects invalid timestamp and outcome", () => {
    const parsed = SelectionDecisionItemSchema.safeParse({
      timestamp: "not-a-date",
      requestId: null,
      model: null,
      outcome: "bad",
      selectedAccountId: null,
      reasonCode: "x",
      candidateCount: 0,
      eligibleCount: 0,
      stickyKeyUsed: false,
      reallocateSticky: false,
      preferEarlierResetAccounts: false,
      selectedPrimaryUsedPercent: null,
      selectedSecondaryUsedPercent: null,
      selectedResetAt: null,
      errorMessage: null,
    });

    expect(parsed.success).toBe(false);
  });
});

describe("SelectionDecisionListResponseSchema", () => {
  it("parses selections array", () => {
    const parsed = SelectionDecisionListResponseSchema.parse({
      selections: [
        {
          timestamp: ISO,
          requestId: null,
          model: null,
          outcome: "no_available_account",
          selectedAccountId: null,
          reasonCode: "no_available_accounts",
          candidateCount: 2,
          eligibleCount: 0,
          stickyKeyUsed: false,
          reallocateSticky: false,
          preferEarlierResetAccounts: true,
          selectedPrimaryUsedPercent: null,
          selectedSecondaryUsedPercent: null,
          selectedResetAt: null,
          errorMessage: "No accounts available",
        },
      ],
    });

    expect(parsed.selections).toHaveLength(1);
  });
});

describe("SelectionOutcomeSchema", () => {
  it("accepts allowed outcomes only", () => {
    expect(SelectionOutcomeSchema.safeParse("selected").success).toBe(true);
    expect(SelectionOutcomeSchema.safeParse("no_available_account").success).toBe(true);
    expect(SelectionOutcomeSchema.safeParse("unknown").success).toBe(false);
  });
});
