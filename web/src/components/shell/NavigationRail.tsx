import type { ElementType } from 'react';
import { ChevronDown } from 'lucide-react';
import { NavigationItem } from '../ui';
import { t } from '../../i18n';

export type NavigationGroup = { label: string; names: string[] };
export type NavigationPage = { name: string; icon: ElementType; label?: string };

/** Light workspace rail: logo, the everyday pages, and the Advanced tools behind one disclosure for people who show them. */
export function NavigationRail({ main, advanced, pages, selected, advancedOpen, onAdvancedToggle, onNavigate }: {
  main: string[]; /** Empty while the Advanced tools are hidden. */ advanced: NavigationGroup[]; pages: NavigationPage[]; selected: string | null; advancedOpen: boolean;
  onAdvancedToggle(open: boolean): void; onNavigate(name: string): void;
}) {
  const base = import.meta.env.BASE_URL;
  const renderItems = (names: string[]) => names.flatMap(name => {
    const page = pages.find(item => item.name === name);
    return page ? [page] : [];
  }).map(({ name, icon: Icon, label }) => {
    const text = label ?? name;
    return <NavigationItem key={name} title={text} selected={selected === name} icon={<Icon size={18} aria-hidden="true" />} aria-label={text} onClick={() => onNavigate(name)}>{text}</NavigationItem>;
  });
  return <aside className="navigation-rail" id="workspace-navigation" aria-label={t('nav.workspaceNavigation')}>
    <a className="brand" href="#overview" aria-label={t('nav.brandHome')}>
      <img className="brand-logo brand-logo-light" src={`${base}brand/modelanvil-logo.svg`} alt="" width="1088" height="240" />
      <img className="brand-logo brand-logo-dark" src={`${base}brand/modelanvil-logo-reversed.svg`} alt="" width="1088" height="240" />
    </a>
    <nav aria-label={t('nav.mainNavigation')}>
      <div className="nav-group">{renderItems(main)}</div>
      {advanced.length > 0 && <details className="advanced-navigation" open={advancedOpen} onToggle={event => onAdvancedToggle(event.currentTarget.open)}>
        <summary>{t('nav.advanced')} <ChevronDown size={16} aria-hidden="true" /></summary>
        <div className="nav-groups">{advanced.map(group => <div className="nav-group" key={group.label}><p className="nav-label">{group.label}</p>{renderItems(group.names)}</div>)}</div>
      </details>}
    </nav>
  </aside>;
}
