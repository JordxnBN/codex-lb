import { useEffect, useState } from "react";

type NewRowsSnapshot = {
  initialized: boolean;
  previousIds: Set<string>;
  newIds: Set<string>;
};

function computeCurrentIds<T>(rows: readonly T[], getRowId: (row: T) => string): Set<string> {
  return new Set(rows.map((row) => getRowId(row)));
}

function setsEqual(left: ReadonlySet<string>, right: ReadonlySet<string>): boolean {
  if (left.size !== right.size) {
    return false;
  }
  for (const value of left) {
    if (!right.has(value)) {
      return false;
    }
  }
  return true;
}

export function useNewRows<T>(
  rows: readonly T[],
  getRowId: (row: T) => string,
): ReadonlySet<string> {
  const [snapshot, setSnapshot] = useState<NewRowsSnapshot>({
    initialized: false,
    previousIds: new Set(),
    newIds: new Set(),
  });

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setSnapshot((previous) => {
      const currentIds = computeCurrentIds(rows, getRowId);

      if (!previous.initialized) {
        return {
          initialized: true,
          previousIds: currentIds,
          newIds: new Set(),
        };
      }

      if (setsEqual(currentIds, previous.previousIds)) {
        return previous;
      }

      const unseenIds = new Set<string>();
      for (const id of currentIds) {
        if (!previous.previousIds.has(id)) {
          unseenIds.add(id);
        }
      }

      return {
        initialized: true,
        previousIds: currentIds,
        newIds: unseenIds,
      };
    });
  }, [rows, getRowId]);

  return snapshot.newIds;
}
