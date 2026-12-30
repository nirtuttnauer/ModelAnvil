/**
 * One copy in the browser of each thing the server knows. Parts of a page that show the same thing read the same copy,
 * so it is asked for once and refreshed at the fastest pace any of them needs. How to use it: docs/engineering/frontend-workspace.md.
 */
import { QueryClient, queryOptions, type Query } from '@tanstack/react-query';
import { getActiveProjectId, onSaved } from './client.ts';

/** How long an answer serves a part of the page that opens after it came. */
const FRESH_MS = 5000;
/** Stands where the project is in the name of a reading of the computer. */
const COMPUTER = 'computer';

export const sharedData = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: FRESH_MS, gcTime: 60_000,
      // A person sees a failed read at once and decides whether to try again.
      retry: false,
      // The server is often this computer, which answers without the internet too.
      networkMode: 'always',
    },
  },
});
// Listen for the reader coming back to this browser tab. A provider component would do this; there is none, so stories and tests need no wrapper.
sharedData.mount();

/**
 * Describe something to share: its name, and how to read it. The copy belongs to one sign-in and one project, so another
 * workspace never sees it. Readings of the computer itself, which no project changes, pass 'computer'.
 */
export function shared<T>(token: string, name: string, read: (signal: AbortSignal) => Promise<T>, scope: 'project' | 'computer' = 'project') {
  const project = scope === 'project' ? getActiveProjectId() : COMPUTER;
  // Requests name the project that is open when they are sent. An answer for another project must not be kept under this one.
  const sameProject = () => { if (scope === 'project' && getActiveProjectId() !== project) throw new Error('The project changed while loading.'); };
  return queryOptions({
    queryKey: [token, project, name],
    enabled: !!token.trim(),
    queryFn: async ({ signal }) => {
      sameProject();
      const value = await read(signal);
      sameProject();
      return value;
    },
  });
}

const ofProject = (query: Query) => query.queryKey[1] !== COMPUTER;

/** Someone asked for the latest, or a teammate changed something: read again what is on screen, and forget the rest. */
export function readAgain(): void {
  sharedData.removeQueries({ type: 'inactive' });
  void sharedData.invalidateQueries({ predicate: ofProject });
}

/**
 * This page saved something. The next part of the page to open reads again instead of showing what was true before. What is
 * on screen stays until its own next reading, so saving many small things, such as labels, does not ask for everything each time.
 */
export function savedSomething(): void {
  // A reading that left before the change would come back with the old answer, so it starts over.
  void sharedData.invalidateQueries({ fetchStatus: 'fetching', predicate: ofProject });
  sharedData.removeQueries({ type: 'inactive' });
  void sharedData.invalidateQueries({ predicate: ofProject, refetchType: 'none' });
}

/** Forget everything, when another person or workspace takes over this page. */
export const forgetShared = () => sharedData.clear();

/** Writes that change nothing a page shows: a live ticket, local counts of use, and the sign-in itself. */
const SHOWS_NOTHING = ['/api/v1/live/', '/api/v1/activation/', '/api/v1/accounts/signout/', '/api/v1/accounts/key/'];
onSaved(path => { if (!SHOWS_NOTHING.some(start => path.startsWith(start))) savedSomething(); });
