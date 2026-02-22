import { Bug, RefreshCw } from "lucide-react";

import { AlertMessage } from "@/components/alert-message";
import { SpinnerBlock } from "@/components/ui/spinner";
import { ProxyDebugFilters } from "@/features/proxy-debug/components/proxy-debug-filters";
import { ProxyDebugTable } from "@/features/proxy-debug/components/proxy-debug-table";
import { useProxySelections } from "@/features/proxy-debug/hooks/use-proxy-selections";

export function ProxyDebugPage() {
  const {
    filters,
    selectionsQuery,
    setLimit,
    setOutcome,
    resetFilters,
    refresh,
  } = useProxySelections();

  const errorMessage =
    selectionsQuery.error instanceof Error ? selectionsQuery.error.message : null;
  const isRefreshing = selectionsQuery.isFetching;
  const selections = selectionsQuery.data?.selections ?? [];

  return (
    <div className="animate-fade-in-up space-y-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-semibold tracking-tight">
            <Bug className="h-5 w-5 text-primary" />
            Proxy Debug
          </h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Recent account-selection decisions with reason codes and usage context.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            void refresh();
          }}
          disabled={isRefreshing}
          aria-label="Refresh proxy debug"
          className="inline-flex h-8 w-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground disabled:pointer-events-none disabled:opacity-50"
          title="Refresh proxy debug"
        >
          <RefreshCw className={`h-4 w-4${isRefreshing ? " animate-spin" : ""}`} />
        </button>
      </div>

      {errorMessage ? <AlertMessage variant="error">{errorMessage}</AlertMessage> : null}

      <ProxyDebugFilters
        limit={filters.limit}
        outcome={filters.outcome}
        onLimitChange={setLimit}
        onOutcomeChange={setOutcome}
        onReset={resetFilters}
      />

      {selectionsQuery.isPending ? (
        <div className="flex items-center justify-center py-16">
          <SpinnerBlock />
        </div>
      ) : (
        <ProxyDebugTable selections={selections} />
      )}
    </div>
  );
}
