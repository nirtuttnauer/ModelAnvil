/** Research session web search helpers. */
export type WebSearchState = { available: boolean; provider: string | null; origin: string | null; reason: string | null; sends?: string };
export type SearchResult = { rank: number; title: string; url: string; origin: string; snippet: string; fetchable: boolean };
export type SearchStep = { operation: 'search'; query: string; provider: string; results: SearchResult[] };

/** The newest web search step, if any, so its results stay visible after reloads. */
export function latestSearch(steps: Record<string, unknown>[]): SearchStep | null {
  for (let i = steps.length - 1; i >= 0; i -= 1) if (steps[i]?.operation === 'search' && Array.isArray(steps[i].results)) return steps[i] as unknown as SearchStep;
  return null;
}
