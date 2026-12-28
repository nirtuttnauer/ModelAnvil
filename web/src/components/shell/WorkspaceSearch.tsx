import { Button } from '../ui';
import { useEffect, useId, useMemo, useRef, useState, type ElementType } from 'react';
import { CornerDownLeft, History, Search, SlidersHorizontal, Zap } from 'lucide-react';
import { hiddenMatches, rankCommands, readRecentPages, rememberPage, type PaletteCommand } from './command-palette';
import { t } from '../../i18n';

export type { PaletteCommand };

type SearchPage = { name: string; label: string; description?: string; keywords?: string; icon?: ElementType };
const groupKeys = { Recent: 'palette.group.recent', Actions: 'palette.group.actions', Pages: 'palette.group.pages' } as const;

/**
 * The command palette (⌘K / Ctrl K): jump to any page, run common actions and reopen recent pages.
 * A combobox with a listbox of results, so arrow keys, Home/End, Enter and Escape all work from the field.
 */
export function WorkspaceSearch({ pages, hidden = [], actions = [], active, onNavigate, onShowHidden }: {
  pages: SearchPage[];
  /** Advanced pages outside this person's menu. A search that finds one offers to show them all. */
  hidden?: SearchPage[];
  onShowHidden?(): void;
  actions?: Omit<PaletteCommand, 'group'>[];
  active?: string;
  onNavigate: (page: string) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const id = useId();
  const [query, setQuery] = useState('');
  const [cursor, setCursor] = useState(0);
  const [recent, setRecent] = useState<string[]>(readRecentPages);

  function openPalette() { setQuery(''); setCursor(0); setRecent(readRecentPages()); dialog.current?.showModal(); input.current?.focus(); }
  useEffect(() => {
    function keydown(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); if (dialog.current?.open) dialog.current.close(); else openPalette(); }
    }
    window.addEventListener('keydown', keydown);
    return () => window.removeEventListener('keydown', keydown);
  }, []);
  useEffect(() => { if (active && pages.some(page => page.name === active)) rememberPage(active); }, [active, pages]);

  const commands = useMemo<PaletteCommand[]>(() => {
    const go = (name: string) => () => onNavigate(name);
    const pageCommands = pages.map(page => ({ id: `page:${page.name}`, label: page.label, description: page.description, keywords: `${page.name} ${page.keywords ?? ''}`, icon: page.icon, group: 'Pages' as const, run: go(page.name) }));
    const recentCommands = recent.filter(name => name !== active).map(name => pageCommands.find(page => page.id === `page:${name}`)).filter((page): page is typeof pageCommands[number] => !!page)
      .map(page => ({ ...page, id: page.id.replace('page:', 'recent:'), group: 'Recent' as const }));
    return [...recentCommands, ...actions.map(action => ({ ...action, group: 'Actions' as const })), ...pageCommands];
  }, [pages, actions, recent, active, onNavigate]);
  const results = useMemo<PaletteCommand[]>(() => {
    const found = rankCommands(commands, query);
    const names = onShowHidden ? hiddenMatches(hidden, query) : [];
    if (!names.length || !onShowHidden) return found;
    return [...found, { id: 'action:advanced', label: t('advanced.find'), description: t('advanced.findDetail', { names: names.slice(0, 3).join(', ') }), icon: SlidersHorizontal, group: 'Actions', keepOpen: true, run: onShowHidden }];
  }, [commands, query, hidden, onShowHidden]);
  const current = Math.min(cursor, Math.max(results.length - 1, 0));

  useEffect(() => { list.current?.querySelector(`[data-index="${current}"]`)?.scrollIntoView({ block: 'nearest' }); }, [current]);

  function run(command: PaletteCommand | undefined) {
    if (!command) return;
    if (command.keepOpen) { setCursor(0); input.current?.focus(); } else dialog.current?.close();
    command.run();
  }
  function keydown(e: React.KeyboardEvent<HTMLInputElement>) {
    const last = results.length - 1;
    const next = e.key === 'ArrowDown' ? (current >= last ? 0 : current + 1) : e.key === 'ArrowUp' ? (current <= 0 ? last : current - 1)
      : e.key === 'Home' && e.ctrlKey ? 0 : e.key === 'End' && e.ctrlKey ? last : null;
    if (next !== null) { e.preventDefault(); setCursor(next); return; }
    if (e.key === 'Enter') { e.preventDefault(); run(results[current]); }
  }

  let lastGroup: string | null = null;
  return <><Button type="button" className="workspace-search" title={t('search.buttonTitle')} onClick={openPalette}><Search size={16} aria-hidden="true" /><span>{t('search.button')}</span><kbd aria-hidden="true">⌘K</kbd></Button>
    <dialog data-ui="dialog" className="command-palette" ref={dialog} aria-label={t('palette.label')} onClick={e => { if (e.target === dialog.current) dialog.current?.close(); }}>
      <div className="command-palette-field">
        <Search size={18} aria-hidden="true" />
        <input ref={input} autoFocus role="combobox" aria-expanded="true" aria-controls={`${id}-list`} aria-activedescendant={results.length ? `${id}-${current}` : undefined} aria-autocomplete="list"
          aria-label={t('palette.input')} placeholder={t('palette.placeholder')} value={query} spellCheck={false}
          onChange={e => { setQuery(e.target.value); setCursor(0); }} onKeyDown={keydown} />
        <kbd aria-hidden="true">Esc</kbd>
      </div>
      <div className="command-palette-list" id={`${id}-list`} role="listbox" aria-label={t('palette.results')} ref={list}>
        {results.map((command, index) => {
          const header = command.group !== lastGroup && !query.trim() ? command.group : null;
          lastGroup = command.group;
          const Icon = (command.icon as ElementType | undefined) ?? (command.group === 'Recent' ? History : command.group === 'Actions' ? Zap : Search);
          return <div key={command.id} role="presentation">
            {header && <div className="command-palette-group" role="presentation">{t(groupKeys[header])}</div>}
            <div id={`${id}-${index}`} role="option" aria-selected={index === current} data-index={index} className="command-palette-option"
              onMouseMove={() => { if (index !== current) setCursor(index); }} onClick={() => run(command)}>
              <span className="command-palette-icon" aria-hidden="true"><Icon size={16} /></span>
              <span className="command-palette-text"><strong>{command.label}</strong>{command.description && <small>{command.description}</small>}</span>
              <span className="command-palette-kind">{index === current ? <CornerDownLeft size={14} aria-label={t('palette.enter')} /> : command.group === 'Actions' ? t('palette.kind.action') : t('palette.kind.page')}</span>
            </div>
          </div>;
        })}
        {!results.length && <p className="command-palette-empty">{t('palette.noMatch', { query })}</p>}
      </div>
      <footer className="command-palette-footer" aria-hidden="true"><span><kbd>↑</kbd><kbd>↓</kbd> {t('palette.move')}</span><span><kbd>↵</kbd> {t('palette.open')}</span><span><kbd>Esc</kbd> {t('palette.close')}</span></footer>
    </dialog></>;
}
