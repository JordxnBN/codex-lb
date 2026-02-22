import { z } from "zod";

export const SelectionOutcomeSchema = z.enum(["selected", "no_available_account"]);

export const SelectionDecisionItemSchema = z.object({
  timestamp: z.string().datetime({ offset: true }),
  requestId: z.string().nullable(),
  model: z.string().nullable(),
  outcome: SelectionOutcomeSchema,
  selectedAccountId: z.string().nullable(),
  reasonCode: z.string(),
  candidateCount: z.number().int().nonnegative(),
  eligibleCount: z.number().int().nonnegative(),
  stickyKeyUsed: z.boolean(),
  reallocateSticky: z.boolean(),
  preferEarlierResetAccounts: z.boolean(),
  selectedPrimaryUsedPercent: z.number().nullable(),
  selectedSecondaryUsedPercent: z.number().nullable(),
  selectedResetAt: z.number().int().nullable(),
  errorMessage: z.string().nullable(),
});

export const SelectionDecisionListResponseSchema = z.object({
  selections: z.array(SelectionDecisionItemSchema),
});

export type SelectionOutcome = z.infer<typeof SelectionOutcomeSchema>;
export type SelectionDecisionItem = z.infer<typeof SelectionDecisionItemSchema>;
export type SelectionDecisionListResponse = z.infer<typeof SelectionDecisionListResponseSchema>;
