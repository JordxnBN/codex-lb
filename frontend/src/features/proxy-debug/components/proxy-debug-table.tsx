import { Inbox } from "lucide-react";
import { useCallback, useState } from "react";

import { EmptyState } from "@/components/empty-state";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { SelectionDecisionItem } from "@/features/proxy-debug/schemas";
import { useNewRows } from "@/hooks/use-new-rows";
import { cn } from "@/lib/utils";
import { formatPercentNullable, formatTimeLong, truncateText } from "@/utils/formatters";

const OUTCOME_CLASS_MAP: Record<string, string> = {
  selected:
    "bg-emerald-500/15 text-emerald-700 border-emerald-500/20 hover:bg-emerald-500/20 dark:text-emerald-400",
  no_available_account:
    "bg-red-500/15 text-red-700 border-red-500/20 hover:bg-red-500/20 dark:text-red-400",
};

const OUTCOME_LABEL_MAP: Record<string, string> = {
  selected: "Selected",
  no_available_account: "No account",
};

function formatResetAtFromEpochSeconds(value: number | null): string {
  if (value === null) {
    return "--";
  }
  const date = new Date(value * 1000);
  if (Number.isNaN(date.getTime())) {
    return String(value);
  }
  const formatted = formatTimeLong(date.toISOString());
  return `${formatted.date} ${formatted.time}`;
}

function formatBooleanFlag(value: boolean): string {
  return value ? "Y" : "N";
}

export type ProxyDebugTableProps = {
  selections: SelectionDecisionItem[];
};

export function ProxyDebugTable({ selections }: ProxyDebugTableProps) {
  const [viewingError, setViewingError] = useState<string | null>(null);
  const getSelectionRowId = useCallback((selection: SelectionDecisionItem) => {
    if (selection.requestId) {
      return `request:${selection.requestId}`;
    }
    return `fallback:${selection.timestamp}:${selection.selectedAccountId ?? "none"}:${selection.reasonCode}`;
  }, []);
  const newRowIds = useNewRows(selections, getSelectionRowId);

  if (selections.length === 0) {
    return (
      <EmptyState
        icon={Inbox}
        title="No selection decisions"
        description="No selection decisions match the current filters."
      />
    );
  }

  return (
    <div className="space-y-3">
      <div className="rounded-xl border bg-card">
        <div className="relative overflow-x-auto">
          <Table className="min-w-[1200px] table-fixed">
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="w-32 pl-4 text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Time</TableHead>
                <TableHead className="w-28 text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Outcome</TableHead>
                <TableHead className="w-56 text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Reason</TableHead>
                <TableHead className="w-40 text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Selected account</TableHead>
                <TableHead className="w-28 text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Model</TableHead>
                <TableHead className="w-28 text-right text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Candidates</TableHead>
                <TableHead className="w-28 text-right text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Eligible</TableHead>
                <TableHead className="w-36 text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Sticky flags</TableHead>
                <TableHead className="w-48 text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Usage metrics</TableHead>
                <TableHead className="w-64 pr-4 text-[11px] font-medium uppercase tracking-wider text-muted-foreground/80">Error</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {selections.map((selection) => {
                const time = formatTimeLong(selection.timestamp);
                const errorMessage = selection.errorMessage || "-";
                const hasLongError = errorMessage !== "-" && errorMessage.length > 72;
                const rowId = getSelectionRowId(selection);

                return (
                  <TableRow
                    key={rowId}
                    data-row-id={rowId}
                    className={cn(newRowIds.has(rowId) ? "animate-row-new" : undefined)}
                  >
                    <TableCell className="pl-4 align-top">
                      <div className="leading-tight">
                        <div className="text-sm font-medium">{time.time}</div>
                        <div className="text-xs text-muted-foreground">{time.date}</div>
                      </div>
                    </TableCell>
                    <TableCell className="align-top">
                      <Badge
                        variant="outline"
                        className={OUTCOME_CLASS_MAP[selection.outcome] ?? OUTCOME_CLASS_MAP.no_available_account}
                      >
                        {OUTCOME_LABEL_MAP[selection.outcome] ?? selection.outcome}
                      </Badge>
                    </TableCell>
                    <TableCell className="w-56 max-w-0 overflow-hidden align-top">
                      <span
                        className="block overflow-hidden text-ellipsis whitespace-nowrap font-mono text-xs"
                        title={selection.reasonCode}
                      >
                        {truncateText(selection.reasonCode, 32)}
                      </span>
                    </TableCell>
                    <TableCell className="w-40 max-w-0 overflow-hidden align-top">
                      <span
                        className="block overflow-hidden text-ellipsis whitespace-nowrap font-mono text-xs"
                        title={selection.selectedAccountId ?? undefined}
                      >
                        {selection.selectedAccountId ? truncateText(selection.selectedAccountId, 28) : "--"}
                      </span>
                    </TableCell>
                    <TableCell className="w-28 max-w-0 overflow-hidden align-top">
                      <span
                        className="block overflow-hidden text-ellipsis whitespace-nowrap font-mono text-xs"
                        title={selection.model ?? undefined}
                      >
                        {selection.model ? truncateText(selection.model, 20) : "--"}
                      </span>
                    </TableCell>
                    <TableCell className="text-right align-top font-mono text-xs tabular-nums">
                      {selection.candidateCount}
                    </TableCell>
                    <TableCell className="text-right align-top font-mono text-xs tabular-nums">
                      {selection.eligibleCount}
                    </TableCell>
                    <TableCell className="align-top">
                      <div className="text-xs leading-tight text-muted-foreground">
                        <div>
                          sticky <span className="font-mono">{formatBooleanFlag(selection.stickyKeyUsed)}</span>
                        </div>
                        <div>
                          reallocate{" "}
                          <span className="font-mono">{formatBooleanFlag(selection.reallocateSticky)}</span>
                        </div>
                        <div>
                          prefer reset{" "}
                          <span className="font-mono">{formatBooleanFlag(selection.preferEarlierResetAccounts)}</span>
                        </div>
                      </div>
                    </TableCell>
                    <TableCell className="align-top font-mono text-xs">
                      <div className="leading-tight">
                        <div>primary {formatPercentNullable(selection.selectedPrimaryUsedPercent)}</div>
                        <div>secondary {formatPercentNullable(selection.selectedSecondaryUsedPercent)}</div>
                        <div className="truncate text-muted-foreground">
                          reset {formatResetAtFromEpochSeconds(selection.selectedResetAt)}
                        </div>
                      </div>
                    </TableCell>
                    <TableCell className="overflow-hidden pr-4 align-top">
                      <div className="flex items-center gap-1.5">
                        <p className="min-w-0 truncate text-xs text-muted-foreground">{errorMessage}</p>
                        {hasLongError ? (
                          <Button
                            type="button"
                            variant="ghost"
                            size="sm"
                            className="h-5 shrink-0 px-1.5 text-[11px]"
                            onClick={() => setViewingError(errorMessage)}
                          >
                            View
                          </Button>
                        ) : null}
                      </div>
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </div>
      </div>

      <Dialog open={viewingError !== null} onOpenChange={(open) => { if (!open) setViewingError(null); }}>
        <DialogContent className="max-h-[80vh] sm:max-w-lg">
          <DialogHeader>
            <DialogTitle>Selection Error Detail</DialogTitle>
            <DialogDescription>Full error message captured for this selection decision.</DialogDescription>
          </DialogHeader>
          <div className="max-h-[50vh] overflow-y-auto rounded-md bg-muted/50 p-3">
            <p className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed">
              {viewingError}
            </p>
          </div>
          <DialogFooter showCloseButton />
        </DialogContent>
      </Dialog>
    </div>
  );
}
