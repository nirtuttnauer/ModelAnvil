/** Pure helpers for the command palette: matching, ranking and the recent-pages list. No React. */

export interface PaletteCommand {
  id: string;
  label: string;
  description?: string;
  keywords?: string;
  icon?: unknown;
  group: 'Recent' | 'Actions' | 'Pages';
  /** Leaves the palette open, for a command that changes what it finds. */
  keepOpen?: boolean;
  run(): void;
}

const RECENT_KEY = 'modelanvil_recent_pages';
const groupOrder: PaletteCommand['group'][] = ['Recent', 'Actions', 'Pages'];

/** Score how well `query` matches `text`: prefix beats word start beats substring beats an in-order subsequence (only when `fuzzy`). 0 means no match. */
export function matchScore(query: string, text: string, fuzzy = true): number {
  const q = query.trim().toLowerCase();
  if (!q) return 1;
  const t = text.toLowerCase();
  if (t.startsWith(q)) return 100 - Math.min(t.length - q.length, 50) / 10;
  if (t.split(/[\s·&/-]+/).some(word => word.startsWith(q))) return 80;
  if (t.includes(q)) return 60;
  if (!fuzzy) return 0;
  let index = 0;
  for (const char of t) if (char === q[index]) index += 1;
  return index === q.length ? 30 - Math.min(t.length, 25) / 5 : 0;
}

export function readRecentPages(): string[] {
  try { const value = JSON.parse(localStorage.getItem(RECENT_KEY) || '[]'); return Array.isArray(value) ? value.filter(item => typeof item === 'string').slice(0, 4) : []; }
  catch { return []; }
}

export function rememberPage(name: string) {
  try { localStorage.setItem(RECENT_KEY, JSON.stringify([name, ...readRecentPages().filter(item => item !== name)].slice(0, 4))); } catch { /* storage may be unavailable */ }
}

/** Rank commands for a query: label matches first, descriptions and keywords count for less. Recent entries show only before typing. */
export function rankCommands(commands: PaletteCommand[], query: string): PaletteCommand[] {
  const typed = query.trim().length > 0;
  return commands
    .filter(command => !(typed && command.group === 'Recent'))
    .map(command => ({ command, score: Math.max(matchScore(query, command.label), matchScore(query, `${command.description ?? ''} ${command.keywords ?? ''}`, false) * 0.6) }))
    .filter(item => item.score > 0)
    .sort((a, b) => typed ? b.score - a.score : groupOrder.indexOf(a.command.group) - groupOrder.indexOf(b.command.group))
    .map(item => item.command);
}

/** Labels of the commands a search would find if they were in the menu. Only real word matches count, so a typo never points somewhere hidden. */
export function hiddenMatches(hidden: Pick<PaletteCommand, 'label' | 'description' | 'keywords'>[], query: string): string[] {
  if (query.trim().length < 2) return [];
  return hidden.map(item => ({ label: item.label, score: Math.max(matchScore(query, item.label, false), matchScore(query, `${item.description ?? ''} ${item.keywords ?? ''}`, false) * 0.6) }))
    .filter(item => item.score > 0).sort((a, b) => b.score - a.score).map(item => item.label);
}
