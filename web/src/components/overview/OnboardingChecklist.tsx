import { useState } from 'react';
import { ArrowRight, Circle, CircleCheck, RefreshCw } from 'lucide-react';
import { Button, Notice } from '../ui';
import type { Project } from '../../api/resources';
import { setupItems, type SetupItem } from '../../api/setup-readiness';
import { useSetupReadiness } from './useSetupReadiness';
import { SkeletonLine, useSlowLoading } from './OverviewLoading';
import { t } from '../../i18n';

/** Setup: every prerequisite on one row, with a single next action. */
export function OnboardingChecklist({ token, refreshKey, activeProject, onNavigate, onOpenConnection, onCreateProject }: {
  token: string; refreshKey: number; activeProject: Project | null;
  onNavigate: (page: string) => void; onOpenConnection: () => void; onCreateProject: () => void;
  onProjectCreated?: (project: Project) => void; onPrerequisiteAdded?: () => void;
}) {
  const { state, loading, error, reload } = useSetupReadiness(token, refreshKey, activeProject);
  const [collapsed, setCollapsed] = useState<boolean>(() => localStorage.getItem('modelanvil_onboarding_collapsed') === 'true');
  const toggle = () => setCollapsed(previous => { const next = !previous; localStorage.setItem('modelanvil_onboarding_collapsed', String(next)); return next; });
  const items = setupItems(state, activeProject, token.trim().length > 0);
  const act = (item: SetupItem) => item.action.kind === 'connection' ? onOpenConnection() : item.action.kind === 'project' ? onCreateProject() : onNavigate(item.action.page ?? 'Training');
  const readyCount = items.filter(item => item.ready).length;
  const next = items.find(item => !item.ready);
  // A refresh keeps the last answer on screen; only a first load has nothing to show yet.
  const pending = loading && !state;
  const slow = useSlowLoading(pending);
  const allReady = !pending && !error && !next;
  return <section data-ui="section" className="setup" aria-labelledby="onboarding-heading" aria-busy={pending}>
    <header data-ui="section-header">
      <div><h2 id="onboarding-heading">{t('setup.title')}</h2><p>{pending ? t('setup.checking') : allReady ? t('setup.allReady') : t('setup.readyCount', { ready: readyCount, total: items.length })}</p>
        <ol className="setup-meter" aria-hidden="true" data-pending={pending || undefined}>{items.map(item => <li key={item.id} data-ready={item.ready || undefined} data-next={!pending && item === next || undefined} />)}</ol></div>
      <div data-ui="actions">
        <Button type="button" variant="quiet" icon aria-label={t('setup.refresh')} title={t('setup.refresh')} disabled={loading && !slow} onClick={reload}><RefreshCw size={16} aria-hidden="true" /></Button>
        <Button type="button" variant="quiet" onClick={toggle} aria-expanded={!collapsed} aria-controls="onboarding-checklist-body">{collapsed ? t('setup.showAll') : t('setup.hideDetails')}</Button>
      </div>
    </header>
    {error && <Notice tone="error" role="alert"><span>{error}</span><Button type="button" onClick={reload}>{t('common.retry')}</Button></Notice>}
    {!error && slow && pending && <Notice tone="caution" role="status"><span>{t('overview.stillLoading')}</span><Button type="button" size="sm" onClick={reload}>{t('common.retry')}</Button></Notice>}
    {pending
      ? <Notice tone="info" className="overview-skeleton-notice" aria-hidden="true"><span className="overview-skeleton-stack"><SkeletonLine width="34%" /><SkeletonLine width="62%" /></span></Notice>
      : allReady
      ? <Notice tone="success"><span><strong>{t('setup.readyToTrain')}</strong></span><Button type="button" variant="primary" onClick={() => onNavigate('Training')}>{t('setup.startTraining')} <ArrowRight size={14} aria-hidden="true" /></Button></Notice>
      : next && <Notice tone="info"><span className="setup-next"><strong>{t('setup.nextAction', { title: next.title })}</strong><small>{next.detail}</small></span><Button type="button" variant="secondary" onClick={() => act(next)}>{next.action.label} <ArrowRight size={14} aria-hidden="true" /></Button></Notice>}
    {!collapsed && <ul id="onboarding-checklist-body" className="setup-rows" aria-label={t('setup.prerequisites')}>
      {items.map(item => <li key={item.id} data-ready={item.ready || undefined} data-next={!pending && item === next || undefined}>
        <span className="setup-icon">{pending ? <SkeletonLine width={18} height={18} round /> : item.ready ? <CircleCheck size={18} aria-hidden="true" className="setup-ready" /> : <Circle size={18} aria-hidden="true" className="setup-missing" />}</span>
        <div><strong>{item.title}</strong><small>{pending ? <SkeletonLine width="78%" /> : item.detail}</small></div>
        {!pending && !item.ready && item !== next && <Button type="button" variant="quiet" size="sm" className="setup-action" onClick={() => act(item)}>{item.action.label}</Button>}
      </li>)}
    </ul>}
  </section>;
}
