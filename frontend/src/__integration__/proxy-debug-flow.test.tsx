import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";

import App from "@/App";
import {
  createDefaultSelectionDecisions,
  createSelectionDecisionListResponse,
} from "@/test/mocks/factories";
import { server } from "@/test/mocks/server";
import { renderWithProviders } from "@/test/utils";

describe("proxy debug flow integration", () => {
  it("loads proxy-debug page and supports manual refresh", async () => {
    const user = userEvent.setup({ delay: null });
    const calls: Array<{ limit: string | null; outcome: string | null }> = [];

    server.use(
      http.get("/api/proxy-debug/selections", ({ request }) => {
        const url = new URL(request.url);
        calls.push({
          limit: url.searchParams.get("limit"),
          outcome: url.searchParams.get("outcome"),
        });
        return HttpResponse.json(
          createSelectionDecisionListResponse(createDefaultSelectionDecisions()),
        );
      }),
    );

    window.history.pushState({}, "", "/proxy-debug");
    renderWithProviders(<App />);

    expect(await screen.findByRole("heading", { name: "Proxy Debug" })).toBeInTheDocument();
    expect(await screen.findByText("selected_by_usage_rank")).toBeInTheDocument();

    await waitFor(() => expect(calls.length).toBeGreaterThan(0));
    expect(calls[0]).toEqual({ limit: "50", outcome: null });

    const callsAfterInitialLoad = calls.length;
    await user.click(screen.getByRole("button", { name: "Refresh proxy debug" }));
    await waitFor(() => expect(calls.length).toBeGreaterThan(callsAfterInitialLoad));

    expect(screen.getByRole("combobox", { name: "Outcome" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Limit" })).toBeInTheDocument();
  });
});
