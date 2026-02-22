import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { HttpResponse, http } from "msw";
import { createElement, type PropsWithChildren } from "react";
import { describe, expect, it, vi } from "vitest";

import { useProxySelections } from "@/features/proxy-debug/hooks/use-proxy-selections";
import {
  createSelectionDecisionListResponse,
  createDefaultSelectionDecisions,
} from "@/test/mocks/factories";
import { server } from "@/test/mocks/server";

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        gcTime: 0,
      },
    },
  });
}

function createWrapper(queryClient: QueryClient) {
  return function Wrapper({ children }: PropsWithChildren) {
    return createElement(QueryClientProvider, { client: queryClient }, children);
  };
}

describe("useProxySelections", () => {
  it("maps filter state to request query params", async () => {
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

    const queryClient = createTestQueryClient();
    const { result } = renderHook(() => useProxySelections(), {
      wrapper: createWrapper(queryClient),
    });

    await waitFor(() => expect(result.current.selectionsQuery.isSuccess).toBe(true));
    expect(calls[0]).toEqual({ limit: "50", outcome: null });

    act(() => {
      result.current.setOutcome("no_available_account");
      result.current.setLimit(100);
    });

    await waitFor(() =>
      expect(
        calls.some((call) => call.limit === "100" && call.outcome === "no_available_account"),
      ).toBe(true),
    );
  });

  it("exposes refresh action via query invalidation", async () => {
    const queryClient = createTestQueryClient();
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");
    const { result } = renderHook(() => useProxySelections(), {
      wrapper: createWrapper(queryClient),
    });

    await waitFor(() => expect(result.current.selectionsQuery.isSuccess).toBe(true));

    await act(async () => {
      await result.current.refresh();
    });

    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: ["proxy-debug", "selections"],
    });
  });
});
