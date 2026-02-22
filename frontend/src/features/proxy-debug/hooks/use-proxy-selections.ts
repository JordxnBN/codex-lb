import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";

import { getProxySelections } from "@/features/proxy-debug/api";
import type { SelectionOutcome } from "@/features/proxy-debug/schemas";

const DEFAULT_LIMIT = 50;
const DEFAULT_OUTCOME: SelectionOutcomeFilter = "all";
const REFRESH_INTERVAL_MS = 15_000;

export type SelectionOutcomeFilter = SelectionOutcome | "all";

function toOutcomeParam(outcome: SelectionOutcomeFilter): SelectionOutcome | undefined {
  return outcome === "all" ? undefined : outcome;
}

export function useProxySelections() {
  const queryClient = useQueryClient();
  const [limit, setLimit] = useState<number>(DEFAULT_LIMIT);
  const [outcome, setOutcome] = useState<SelectionOutcomeFilter>(DEFAULT_OUTCOME);

  const outcomeParam = useMemo(() => toOutcomeParam(outcome), [outcome]);
  const queryParams = useMemo(
    () => ({
      limit,
      outcome: outcomeParam ?? null,
    }),
    [limit, outcomeParam],
  );

  const selectionsQuery = useQuery({
    queryKey: ["proxy-debug", "selections", queryParams],
    queryFn: () =>
      getProxySelections({
        limit,
        outcome: outcomeParam,
      }),
    placeholderData: keepPreviousData,
    refetchInterval: REFRESH_INTERVAL_MS,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: true,
  });

  const refresh = async () => {
    await queryClient.invalidateQueries({ queryKey: ["proxy-debug", "selections"] });
  };

  const resetFilters = () => {
    setLimit(DEFAULT_LIMIT);
    setOutcome(DEFAULT_OUTCOME);
  };

  return {
    filters: {
      limit,
      outcome,
    },
    selectionsQuery,
    setLimit,
    setOutcome,
    resetFilters,
    refresh,
  };
}
