import { renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { useNewRows } from "@/hooks/use-new-rows";

type Row = { id: string };

const GET_ROW_ID = (row: Row) => row.id;

describe("useNewRows", () => {
  it("returns no new rows on first load", async () => {
    const { result } = renderHook(() => useNewRows([{ id: "row-1" }], GET_ROW_ID));

    await waitFor(() => {
      expect(result.current.size).toBe(0);
    });
  });

  it("marks only unseen rows as new", async () => {
    const { result, rerender } = renderHook(
      ({ rows }: { rows: Row[] }) => useNewRows(rows, GET_ROW_ID),
      {
        initialProps: {
          rows: [{ id: "row-1" }, { id: "row-2" }],
        },
      },
    );

    await waitFor(() => {
      expect(result.current.size).toBe(0);
    });

    rerender({
      rows: [{ id: "row-1" }, { id: "row-2" }, { id: "row-3" }],
    });

    await waitFor(() => {
      expect(result.current).toEqual(new Set(["row-3"]));
    });
  });

  it("returns no new rows for unchanged datasets", async () => {
    const rows = [{ id: "row-1" }, { id: "row-2" }];
    const { result, rerender } = renderHook(
      ({ value }: { value: Row[] }) => useNewRows(value, GET_ROW_ID),
      {
        initialProps: {
          value: rows,
        },
      },
    );

    await waitFor(() => {
      expect(result.current.size).toBe(0);
    });

    rerender({
      value: [...rows],
    });

    await waitFor(() => {
      expect(result.current.size).toBe(0);
    });
  });

  it("detects mixed old and new rows", async () => {
    const { result, rerender } = renderHook(
      ({ rows }: { rows: Row[] }) => useNewRows(rows, GET_ROW_ID),
      {
        initialProps: {
          rows: [{ id: "row-1" }, { id: "row-2" }, { id: "row-3" }],
        },
      },
    );

    await waitFor(() => {
      expect(result.current.size).toBe(0);
    });

    rerender({
      rows: [{ id: "row-2" }, { id: "row-3" }, { id: "row-4" }],
    });

    await waitFor(() => {
      expect(result.current).toEqual(new Set(["row-4"]));
    });
  });
});

