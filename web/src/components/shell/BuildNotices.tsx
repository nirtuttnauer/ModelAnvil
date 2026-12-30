import { useEffect, useState } from 'react';
import { Bell, BellOff } from 'lucide-react';
import { errorMessage, getActiveProjectId } from '../../api/client';
import { BUILDS_CHANGED, buildsNeedingYou, readNoticeSetting, saveNoticeSetting, seenStops, type NoticeSetting } from '../../api/build-notices';
import { sharedData } from '../../api/shared-data';
import { buildsRead } from '../../api/shared-reads';
import { useShared } from '../shared/useShared';
import { SegmentedControl } from '../primitives';
import { t } from '../../i18n';

const CHECK_MS = 60_000;

/** The desktop app's switch for system notifications about builds. A browser has no such switch, so it shows nothing there. */
export function BuildNotices({ token }: { token: string }) {
  const [setting, setSetting] = useState<NoticeSetting | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    readNoticeSetting(token, controller.signal).then(value => { if (!controller.signal.aborted) setSetting(value); }).catch(() => { /* no switch without an answer */ });
    return () => controller.abort();
  }, [token]);
  if (!setting?.available) return null;
  async function change(value: 'on' | 'off') {
    const before = setting;
    setSetting({ available: true, enabled: value === 'on' }); setError('');
    try { setSetting(await saveNoticeSetting(token, value === 'on')); } catch (e) { setSetting(before); setError(errorMessage(e)); }
  }
  return <div className="theme-control"><span>{t('notices.label')}</span>
    <SegmentedControl<'on' | 'off'> label={t('notices.aria')} value={setting.enabled ? 'on' : 'off'} onChange={value => void change(value)} options={[
      { value: 'on', label: <><Bell size={14} aria-hidden="true" />{t('notices.on')}</> },
      { value: 'off', label: <><BellOff size={14} aria-hidden="true" />{t('notices.off')}</> },
    ]} />
    {error && <p role="alert" className="muted">{error}</p>}
  </div>;
}

/** How many builds need someone in this project, checked every minute and whenever a build on screen changes. */
export function useBuildsNeedingYou(token: string, project: string): number {
  const [, look] = useState(0);
  const { data } = useShared({
    ...buildsRead(token), select: builds => buildsNeedingYou(builds, seenStops()),
    // Before the projects have loaded, a request would not say which one it is about.
    enabled: !!token && !!project && getActiveProjectId() === project,
    // The title is there for someone in another tab, so it goes on while this one is hidden.
    refetchInterval: CHECK_MS, refetchIntervalInBackground: true,
  });
  useEffect(() => {
    const changed = () => { look(value => value + 1); void sharedData.invalidateQueries({ queryKey: buildsRead(token).queryKey }); };
    window.addEventListener(BUILDS_CHANGED, changed);
    return () => window.removeEventListener(BUILDS_CHANGED, changed);
  }, [token]);
  return data ?? 0;
}
