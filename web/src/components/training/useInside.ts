import { useEffect, useState } from 'react';
import { apiRequest } from '../../api/client';
import { arrange, mergeRows, type Inside, type InsideAnswer, type InsideRow } from '../../api/inside';

const POLL_MS = 2000, SLOWEST_MS = 30000;
const nothing: Inside = { start: null, layers: [], trend: null, looks: [], maps: [] };

/** Follows a run's measurements while it trains, and reads them once more when it has ended. */
export function useInside(token: string, runId: string, live: boolean): Inside {
  const [state, setState] = useState<{ runId: string; inside: Inside }>({ runId, inside: nothing });
  useEffect(() => {
    const controller = new AbortController();
    let rows: InsideRow[] = [], cursor: string | null = null, timer = 0, wait = POLL_MS;
    const read = async () => {
      try {
        const query: string = cursor ? `?since=${encodeURIComponent(cursor)}` : '';
        const answer: InsideAnswer = await apiRequest<InsideAnswer>(`/api/v1/training-runs/${runId}/inside/${query}`, token, { signal: controller.signal });
        if (controller.signal.aborted) return;
        cursor = answer.cursor;
        rows = mergeRows(rows, answer.rows ?? []);
        setState({ runId, inside: arrange(rows) });
        wait = POLL_MS;
      } catch {
        // The page's own refresh already says when the connection is lost; what was read stays on the screen.
        wait = Math.min(SLOWEST_MS, wait * 2);
      }
      if (live && !controller.signal.aborted) timer = window.setTimeout(read, wait);
    };
    void read();
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [token, runId, live]);
  return state.runId === runId ? state.inside : nothing;
}
