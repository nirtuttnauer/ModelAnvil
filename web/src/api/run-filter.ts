/** Search the training history by anything a row shows. No React. */

/**
 * Keep runs whose visible text matches the query. `text` returns the row's
 * displayable strings (name, method, dataset, status); matching is
 * case-insensitive and ignores surrounding whitespace. An empty query keeps
 * every run in the given order.
 */
export function filterRuns<T>(runs: T[], query: string, text: (run: T) => Array<string | null | undefined>): T[] {
  const needle = query.trim().toLowerCase();
  if (!needle) return runs;
  return runs.filter(run => text(run).filter(Boolean).join(' ').toLowerCase().includes(needle));
}
