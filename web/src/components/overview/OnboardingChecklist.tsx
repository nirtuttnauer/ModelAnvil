import { useState } from 'react';
import { ArrowRight, Circle, CircleCheck, RefreshCw } from 'lucide-react';
import { Button, Notice } from '../ui';
import type { Project } from '../../api/resources';
import { setupItems, type SetupItem } from '../../api/setup-readiness';
import { useSetupReadiness } from './useSetupReadiness';
import { t } from '../../i18n';

/** Setup: every prerequisite on one row, with a single next action. Compact shows only the meter line until "Show all". */
export function OnboardingChecklist({ token, refreshKey, activeProject, onNavigate, onOpenConnection, onCreateProject, compact }: {
  token: string; refreshKey: number; activeProject: Project | null;
  onNavigate: (page: string) => void; onOpenConnection: () => void; onCreateProject: () => void;
  onProjectCreated?: (project: Project) => void; onPrerequisiteAdded?: () => void;
  /** Another card leads the page: start collapsed and hold back the next-action notice while collapsed. */
  compact?: boolean;
}) {
  const { state, loading, error, reload } = useSetupReadiness(token, refreshKey, activeProject);
  const [collapsed, setCollapsed] = useState<boolean>(() => {
    const saved = localStorage.getItem('modelanvil_onboarding_collapsed');
    return saved === 'true' || (!!compact && saved === null);
  });
  const toggle = () => setCollapsed(previous => { const next = !previous; localStorage.setItem('modelanvil_onboarding_collapsed', String(next)); return next; });
  const items = setupItems(state, activeProject, token.trim().length > 0);
  const act = (item: SetupItem) => item.action.kind === 'connection' ? onOpenConnection() : item.action.kind === 'project' ? onCreateProject() : onNavigate(item.action.page ?? 'Training');
  const readyCount = items.filter(item => item.ready).length;
  const next = items.find(item => !item.ready);
  const allReady = !loading && !error && !next;
  return <section data-ui="section" className="setup" aria-labelledby="onboarding-heading">
    <header data-ui="section-header">
      <div><h2 id="onboarding-heading">{t('setup.title')}</h2><p>{loading ? t('setup.checking') : allReady ? t('setup.allReady') : t('setup.readyCount', { ready: readyCount, total: items.length })}</p>
        {!loading && <ol className="setup-meter" aria-hidden="true">{items.map(item => <li key={item.id} data-ready={item.ready || undefined} data-next={item === next || undefined} />)}</ol>}</div>
      <div data-ui="actions">
        <Button type="button" variant="quiet" icon aria-label={t('setup.refresh')} title={t('setup.refresh')} disabled={loading} onClick={reload}><RefreshCw size={16} aria-hidden="true" /></Button>
        <Button type="button" variant="quiet" onClick={toggle} aria-expanded={!collapsed} aria-controls="onboarding-checklist-body">{collapsed ? t('setup.showAll') : t('setup.hideDetails')}</Button>
      </div>
    </header>
    {error && <Notice tone="error" role="alert"><span>{error}</span><Button type="button" onClick={reload}>{t('common.retry')}</Button></Notice>}
    {compact && collapsed ? null : allReady
      ? <Notice tone="success"><span><strong>{t('setup.readyToTrain')}</strong></span><Button type="button" variant="primary" onClick={() => onNavigate('Training')}>{t('setup.startTraining')} <ArrowRight size={14} aria-hidden="true" /></Button></Notice>
      : !loading && next && <Notice tone="info"><span className="setup-next"><strong>{t('setup.nextAction', { title: next.title })}</strong><small>{next.detail}</small></span><Button type="button" variant="secondary" onClick={() => act(next)}>{next.action.label} <ArrowRight size={14} aria-hidden="true" /></Button></Notice>}
    {!collapsed && <ul id="onboarding-checklist-body" className="setup-rows" aria-label={t('setup.prerequisites')}>
      {items.map(item => <li key={item.id} data-ready={item.ready || undefined} data-next={item === next || undefined}>
        <span className="setup-icon">{item.ready ? <CircleCheck size={18} aria-hidden="true" className="setup-ready" /> : <Circle size={18} aria-hidden="true" className="setup-missing" />}</span>
        <div><strong>{item.title}</strong><small>{loading ? t('setup.checkingShort') : item.detail}</small></div>
        {!loading && !item.ready && item !== next && <Button type="button" variant="quiet" size="sm" className="setup-action" onClick={() => act(item)}>{item.action.label}</Button>}
      </li>)}
    </ul>}
  </section>;
}
