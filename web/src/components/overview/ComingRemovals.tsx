import { useEffect, useState } from 'react';
import { errorMessage } from '../../api/client';
import { comingShown, keepBuild, readComing, type Coming } from '../../api/kept';
import { buildHash } from '../../api/model-builds';
import { getLocale, t } from '../../i18n';
import { Button, Notice } from '../ui';
import '../shell/kept-data.css';

const date = (at: string) => new Date(at).toLocaleDateString(getLocale(), { dateStyle: 'medium' });

/** The builds the limit for unused builds deletes next. The seven days start when an administrator had this on screen. */
export function ComingRemovals({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [coming, setComing] = useState<Coming | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    readComing(token, controller.signal).then(value => { if (!controller.signal.aborted) setComing(value); }).catch(() => { /* nothing goes that was not shown */ });
    return () => controller.abort();
  }, [token, refreshKey]);
  const ids = coming?.may_change ? coming.builds.map(build => build.build_id).join(',') : '';
  useEffect(() => {
    if (!ids) return;
    // A page in a background tab was not seen by anyone yet.
    const tell = () => { if (document.visibilityState === 'visible') { document.removeEventListener('visibilitychange', tell); comingShown(token, ids.split(',')).catch(() => { /* asked again next time */ }); } };
    document.addEventListener('visibilitychange', tell);
    tell();
    return () => document.removeEventListener('visibilitychange', tell);
  }, [token, ids]);
  async function keep(id: string) {
    setBusy(true); setError('');
    try { setComing(await keepBuild(token, id)); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  if (!coming?.builds.length) return null;
  return <Notice tone="caution" as="section" className="coming-removals" aria-labelledby="coming-removals-title">
    <h2 id="coming-removals-title">{t('coming.title')}</h2>
    <p>{t('coming.lead')}</p>
    {error && <p role="alert">{error}</p>}
    <ul>{coming.builds.map(({ build_id, last_used, removed_after, ...build }) => <li key={build_id}>
      <span><a href={buildHash(build_id)}><bdi>{t('coming.item', build)}</bdi></a><small>{t('coming.when', { used: date(last_used), date: date(removed_after) })}</small></span>
      {coming.may_change && <Button type="button" size="sm" disabled={busy} aria-label={t('coming.keepOf', build)} onClick={() => void keep(build_id)}>{t('coming.keep')}</Button>}
    </li>)}</ul>
  </Notice>;
}
