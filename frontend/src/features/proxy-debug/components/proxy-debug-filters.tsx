import { RotateCcw } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { SelectionOutcomeFilter } from "@/features/proxy-debug/hooks/use-proxy-selections";

const LIMIT_OPTIONS = [25, 50, 100, 200] as const;

export type ProxyDebugFiltersProps = {
  limit: number;
  outcome: SelectionOutcomeFilter;
  onLimitChange: (limit: number) => void;
  onOutcomeChange: (outcome: SelectionOutcomeFilter) => void;
  onReset: () => void;
};

export function ProxyDebugFilters({
  limit,
  outcome,
  onLimitChange,
  onOutcomeChange,
  onReset,
}: ProxyDebugFiltersProps) {
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-xl border bg-card p-4">
      <div className="flex items-center gap-2">
        <span className="text-xs font-medium text-muted-foreground">Outcome</span>
        <Select value={outcome} onValueChange={(value) => onOutcomeChange(value as SelectionOutcomeFilter)}>
          <SelectTrigger size="sm" className="w-44" aria-label="Outcome">
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="start">
            <SelectItem value="all">All outcomes</SelectItem>
            <SelectItem value="selected">Selected</SelectItem>
            <SelectItem value="no_available_account">No account</SelectItem>
          </SelectContent>
        </Select>
      </div>

      <div className="flex items-center gap-2">
        <span className="text-xs font-medium text-muted-foreground">Limit</span>
        <Select value={String(limit)} onValueChange={(value) => onLimitChange(Number(value))}>
          <SelectTrigger size="sm" className="w-24" aria-label="Limit">
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="start">
            {LIMIT_OPTIONS.map((option) => (
              <SelectItem key={option} value={String(option)}>
                {option}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      <Button
        type="button"
        variant="ghost"
        size="sm"
        onClick={onReset}
        className="h-8 gap-1.5 text-xs text-muted-foreground"
      >
        <RotateCcw className="h-3 w-3" aria-hidden="true" />
        Reset
      </Button>
    </div>
  );
}
