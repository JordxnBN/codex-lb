import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { ProxyDebugTable } from "@/features/proxy-debug/components/proxy-debug-table";
import { createSelectionDecisionItem } from "@/test/mocks/factories";

describe("ProxyDebugTable", () => {
  it("renders selection rows", () => {
    const selections = [
      createSelectionDecisionItem({
        reasonCode: "selected_by_usage_rank",
        selectedAccountId: "acc_alpha",
      }),
    ];

    render(<ProxyDebugTable selections={selections} />);

    expect(screen.getByText("selected_by_usage_rank")).toBeInTheDocument();
    expect(screen.getByText("acc_alpha")).toBeInTheDocument();
    expect(screen.getByText("Selected")).toBeInTheDocument();
  });

  it("renders empty state when no decisions exist", () => {
    render(<ProxyDebugTable selections={[]} />);

    expect(screen.getByText("No selection decisions")).toBeInTheDocument();
  });

  it("opens dialog for long error messages", async () => {
    const user = userEvent.setup();
    const longError = "x".repeat(140);
    const selections = [
      createSelectionDecisionItem({
        outcome: "no_available_account",
        selectedAccountId: null,
        reasonCode: "no_available_accounts",
        errorMessage: longError,
      }),
    ];

    render(<ProxyDebugTable selections={selections} />);

    await user.click(screen.getByRole("button", { name: "View" }));

    expect(screen.getByText("Selection Error Detail")).toBeInTheDocument();
    expect(within(screen.getByRole("dialog")).getByText(longError)).toBeInTheDocument();
  });

  it("animates only newly introduced selection rows after first load", () => {
    const initialSelections = [
      createSelectionDecisionItem({
        requestId: "req_select_1",
        reasonCode: "selected_by_usage_rank",
      }),
    ];

    const { rerender, container } = render(<ProxyDebugTable selections={initialSelections} />);

    const initialRow = container.querySelector('[data-row-id="request:req_select_1"]');
    expect(initialRow?.className).not.toContain("animate-row-new");

    const nextSelections = [
      ...initialSelections,
      createSelectionDecisionItem({
        requestId: "req_select_2",
        timestamp: "2026-01-01T12:02:00+00:00",
        reasonCode: "selected_with_sticky_reuse",
      }),
    ];

    rerender(<ProxyDebugTable selections={nextSelections} />);

    const existingRow = container.querySelector('[data-row-id="request:req_select_1"]');
    const newRow = container.querySelector('[data-row-id="request:req_select_2"]');

    expect(existingRow?.className).not.toContain("animate-row-new");
    expect(newRow?.className).toContain("animate-row-new");
  });
});
