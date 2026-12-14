import type { ElementType } from 'react';
import { ChevronDown } from 'lucide-react';
import { NavigationItem } from '../ui';
import { t } from '../../i18n';

export type NavigationGroup = { label: string; names: string[] };
export type NavigationPage = { name: string; icon: ElementType; label?: string };

/** Light workspace rail: logo, the primary group, and the other groups behind one disclosure. */
export function NavigationRail({ groups, pages, selected, advancedOpen, onAdvancedToggle, onNavigate }: {
  groups: NavigationGroup[]; pages: NavigationPage[]; selected: string; advancedOpen: boolean;
  onAdvancedToggle(open: boolean): void; onNavigate(name: string): void;
}) {
  const base = import.meta.env.BASE_URL;
  const renderGroup = (group: NavigationGroup) => {
    const items = group.names.flatMap(name => {
      const page = pages.find(item => item.name === name);
      return page ? [page] : [];
    });
    return <div className="nav-group" key={group.label}>
      <p className="nav-label">{group.label}</p>
      {items.map(({ name, icon: Icon, label }) => {
        const text = label ?? name;
        return <NavigationItem key={name} title={text} selected={selected === name} icon={<Icon size={18} aria-hidden="true" />} aria-label={text} onClick={() => onNavigate(name)}>{text}</NavigationItem>;
      })}
    </div>;
  };
  return <aside className="navigation-rail" id="workspace-navigation" aria-label={t('nav.workspaceNavigation')}>
    <a className="brand" href="#overview" aria-label={t('nav.brandHome')}>
      <img className="brand-logo brand-logo-light" src={`${base}brand/modelanvil-logo.svg`} alt="" width="1088" height="240" />
      <img className="brand-logo brand-logo-dark" src={`${base}brand/modelanvil-logo-reversed.svg`} alt="" width="1088" height="240" />
    </a>
    <nav aria-label={t('nav.mainNavigation')}>
      {groups.slice(0, 1).map(renderGroup)}
      {groups.length > 1 && <details className="advanced-navigation" open={advancedOpen} onToggle={event => onAdvancedToggle(event.currentTarget.open)}>
        <summary>{t('nav.more')} <ChevronDown size={16} aria-hidden="true" /></summary>
        <div className="nav-groups">{groups.slice(1).map(renderGroup)}</div>
      </details>}
    </nav>
  </aside>;
}
