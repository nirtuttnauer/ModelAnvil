/**
 * Screen-reader announcements through two shared, visually hidden live regions.
 *
 * Streaming text is not announced token by token: callers announce once when work
 * starts and once with the finished result. The regions are created on first use,
 * so this works in the app, Storybook and tests without a provider.
 */
export type Politeness = 'polite' | 'assertive';

const MAX_LENGTH = 600;
const regions: Partial<Record<Politeness, HTMLElement>> = {};

function region(politeness: Politeness): HTMLElement | null {
  if (typeof document === 'undefined') return null;
  const existing = regions[politeness];
  if (existing?.isConnected) return existing;
  const element = document.createElement('div');
  element.dataset.announcer = politeness;
  element.setAttribute('aria-live', politeness);
  element.setAttribute('aria-atomic', 'true');
  element.setAttribute('role', politeness === 'assertive' ? 'alert' : 'status');
  element.className = 'visually-hidden';
  document.body.append(element);
  regions[politeness] = element;
  return element;
}

/** Shorten long text at a word boundary so a reply is read as a summary, not a wall. */
export function announcementText(text: string, max = MAX_LENGTH): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length <= max) return clean;
  const cut = clean.slice(0, max);
  const space = cut.lastIndexOf(' ');
  return `${(space > max * 0.6 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

export function announce(message: string, politeness: Politeness = 'polite') {
  const element = region(politeness);
  if (!element) return;
  const text = announcementText(message);
  // Clear first so repeating the same message is announced again.
  element.textContent = '';
  window.setTimeout(() => { element.textContent = text; }, 60);
}
