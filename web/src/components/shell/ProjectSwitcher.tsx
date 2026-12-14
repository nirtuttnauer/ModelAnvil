import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react';
import { Check, ChevronsUpDown, Plus, Search } from 'lucide-react';
import { t } from '../../i18n';
import './project-switcher.css';

import { filterProjects, type SwitcherProject } from './project-switcher-data';

const SEARCH_FROM = 6;

/** The organization and project in the top bar, as one button that opens a searchable project list. */
export function ProjectSwitcher({ organization, projects, activeId, loading, disabled, onSelect, onCreate }: {
  organization: string; projects: SwitcherProject[]; activeId: string | null; loading: boolean; disabled: boolean;
  onSelect(id: string): void; onCreate(): void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [cursor, setCursor] = useState(0);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const listId = useId();
  const active = projects.find(project => project.id === activeId);
  const shown = filterProjects(projects, query);
  const options = [...shown.map(project => project.id), 'create'];

  useEffect(() => {
    if (!open) return;
    setQuery(''); setCursor(Math.max(0, shown.findIndex(project => project.id === activeId)));
    const onPointer = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) setOpen(false); };
    document.addEventListener('pointerdown', onPointer);
    requestAnimationFrame(() => (search.current ?? list.current)?.focus());
    return () => document.removeEventListener('pointerdown', onPointer);
  }, [open]);
  useEffect(() => { setCursor(0); }, [query]);

  function choose(id: string) {
    setOpen(false);
    trigger.current?.focus();
    if (id === 'create') onCreate(); else if (id !== activeId) onSelect(id);
  }
  function onKeyDown(event: KeyboardEvent) {
    if (event.key === 'Escape') { event.preventDefault(); setOpen(false); trigger.current?.focus(); }
    else if (event.key === 'ArrowDown') { event.preventDefault(); setCursor(value => Math.min(options.length - 1, value + 1)); }
    else if (event.key === 'ArrowUp') { event.preventDefault(); setCursor(value => Math.max(0, value - 1)); }
    else if (event.key === 'Enter') { event.preventDefault(); if (options[cursor]) choose(options[cursor]); }
    else if (event.key === 'Tab') setOpen(false);
  }

  const label = active?.name ?? (loading ? t('shell.loadingProject') : t('shell.selectProject'));
  return <div className="project-switcher" ref={root}>
    <button ref={trigger} type="button" className="project-switcher-trigger" aria-haspopup="listbox" aria-expanded={open} aria-controls={open ? listId : undefined}
      disabled={disabled} onClick={() => setOpen(value => !value)} title={`${organization} · ${label}`}>
      <span className="project-switcher-avatar" aria-hidden="true">{(active?.name ?? organization).trim().charAt(0).toUpperCase() || '·'}</span>
      <span className="project-switcher-names">
        <span className="project-switcher-org">{organization}</span>
        <span className="project-switcher-project"><span className="sr-only">{t('shell.project')}: </span>{label}</span>
      </span>
      <ChevronsUpDown size={14} aria-hidden="true" className="project-switcher-chevron" />
    </button>
    {open && <div className="project-switcher-panel" onKeyDown={onKeyDown}>
      {projects.length >= SEARCH_FROM && <label className="project-switcher-search">
        <Search size={14} aria-hidden="true" />
        <input ref={search} type="search" value={query} onChange={event => setQuery(event.target.value)} placeholder={t('switcher.search')} aria-label={t('switcher.search')}
          aria-controls={listId} aria-activedescendant={options[cursor] ? `${listId}-${options[cursor]}` : undefined} />
      </label>}
      <p className="project-switcher-heading">{t('switcher.projectsIn', { organization })}</p>
      <ul ref={list} id={listId} role="listbox" aria-label={t('switcher.projects')} tabIndex={projects.length >= SEARCH_FROM ? -1 : 0}
        aria-activedescendant={options[cursor] ? `${listId}-${options[cursor]}` : undefined}>
        {shown.map((project, index) => <li key={project.id} id={`${listId}-${project.id}`} role="option" aria-selected={project.id === activeId}
          data-cursor={cursor === index || undefined} onPointerEnter={() => setCursor(index)} onClick={() => choose(project.id)}>
          <span className="project-switcher-avatar" aria-hidden="true">{project.name.trim().charAt(0).toUpperCase()}</span>
          <span className="project-switcher-names"><span className="project-switcher-project">{project.name}</span></span>
          {project.id === activeId && <Check size={16} aria-hidden="true" className="project-switcher-check" />}
        </li>)}
        {shown.length === 0 && <li className="project-switcher-empty" role="presentation">{t('switcher.noMatch')}</li>}
        <li id={`${listId}-create`} role="option" aria-selected={false} className="project-switcher-create" data-cursor={cursor === options.length - 1 || undefined}
          onPointerEnter={() => setCursor(options.length - 1)} onClick={() => choose('create')}>
          <span className="project-switcher-avatar" aria-hidden="true"><Plus size={14} /></span>
          <span className="project-switcher-project">{t('switcher.create')}</span>
        </li>
      </ul>
    </div>}
  </div>;
}
