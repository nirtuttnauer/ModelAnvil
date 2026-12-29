import { useCallback, useEffect, useState } from 'react';
import { Trash2 } from 'lucide-react';
import { Button, Checkbox, Dialog, Notice } from '../ui';
import { ApiRequestError, errorMessage } from '../../api/client';
import { deleteBuild, readDeletion, type BuildSummary, type DeletionItem, type DeletionPreview, type DeletionProgress, type KeptItem } from '../../api/model-builds';
import { removeDeployment } from '../../api/deployments';
import { BUILDS_CHANGED } from '../../api/build-notices';
import { formatBytes } from '../../api/system-monitor';
import { getLocale, t, type MessageKey } from '../../i18n';

const POLL_MS = 1500;
const USERS = ['build', 'deployment', 'training', 'model', 'dataset', 'evaluation', 'app_feedback', 'research', 'recipe', 'shared', 'release', 'labeling', 'examples', 'test', 'source'];

/** Delete a build with everything it made: first the list of what goes and what stays, then the deletion until it is finished. */
export function DeleteBuild({ token, build, onDeleted }: { token: string; build: Pick<BuildSummary, 'build_id' | 'name' | 'deleting'>; onDeleted?(): void }) {
  const [open, setOpen] = useState(false);
  const [found, setFound] = useState<DeletionPreview | DeletionProgress | null>(null);
  const [source, setSource] = useState(false);
  const [error, setError] = useState('');
  const [changed, setChanged] = useState(false);
  const [busy, setBusy] = useState(false);
  const id = build.build_id;
  const progress = found?.state ? found as DeletionProgress : null;
  const shown = found && !found.state ? found as DeletionPreview : null;
  const moving = progress?.state === 'stopping' || progress?.state === 'files';

  const load = useCallback(async (signal?: AbortSignal) => {
    try { const next = await readDeletion(token, id, source, signal); if (!signal?.aborted) { setFound(next); setError(''); } }
    catch (e) { if (!signal?.aborted) setError(errorMessage(e)); }
  }, [token, id, source]);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [open, load]);
  // Asking how far it is also carries it on, so the deletion doesn't wait for the background.
  useEffect(() => {
    if (!open || !moving) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => void load(controller.signal), POLL_MS);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [open, moving, found, error, load]);

  async function remove(digest: string) {
    setBusy(true); setError(''); setChanged(false);
    try { setFound(await deleteBuild(token, id, digest, source)); }
    catch (e) {
      if (e instanceof ApiRequestError && e.status === 409) { await load(); setChanged(true); } else setError(errorMessage(e));
    } finally { setBusy(false); }
  }
  async function free(name: string) {
    setBusy(true); setError('');
    try { await removeDeployment(token, name); await load(); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  function close() {
    setOpen(false); setChanged(false);
    if (progress?.state === 'done') { window.dispatchEvent(new Event(BUILDS_CHANGED)); onDeleted?.(); } else setFound(null);
  }

  const used = !!shown && (shown.serving.length > 0 || shown.trying.length > 0);
  const yours = shown?.with_source || shown?.kept.some(item => item.reason === 'yours');
  return <div className="build-delete">
    <Button type="button" variant="quiet" size="sm" onClick={() => setOpen(true)}><Trash2 size={16} aria-hidden="true" />{t(build.deleting ? 'delete.follow' : 'delete.open')}</Button>
    <Dialog open={open} onClose={close} size="lg" title={t(progress?.state === 'done' ? 'delete.doneTitle' : 'delete.title', { name: build.name })}
      footer={shown ? <><Button type="button" variant="quiet" onClick={close}>{t('common.cancel')}</Button>
        <Button type="button" variant="primary" disabled={busy || used} onClick={() => void remove(shown.digest)}><Trash2 size={16} aria-hidden="true" />{t('delete.confirm')}</Button></>
        : <>{moving && progress.error && <Button type="button" variant="primary" disabled={busy} onClick={() => void remove('')}>{t('common.tryAgain')}</Button>}
          <Button type="button" variant={progress?.state === 'done' ? 'primary' : 'quiet'} onClick={close}>{t('common.close')}</Button></>}>
      {open && <div className="delete-build" aria-busy={busy || moving || !found}>
        {error && <Notice tone="error" role="alert">{error}</Notice>}
        {!found && !error && <p role="status" className="muted">{t('delete.looking')}</p>}
        {progress && <div role="status">
          {progress.state === 'done' ? <p>{t('delete.done', { files: progress.summary.files ?? 0 })}</p>
            : progress.error ? <Notice tone="caution">{t('delete.stopped')}</Notice>
            : <p>{progress.state === 'files' ? t('delete.files', { files: progress.files_left }) : t('delete.stopping')}</p>}
          {moving && <p className="muted">{t('delete.leave')}</p>}
        </div>}
        {shown && <>
          <Notice tone="caution"><p><strong>{t('delete.forever')}</strong> {t('delete.foreverMore')}</p></Notice>
          {changed && <Notice tone="info" role="alert">{t('delete.changed')}</Notice>}
          {used && <Notice tone="error">
            {shown.serving.map(name => <p key={name}>{t('delete.inUse', { name })}{' '}
              <Button type="button" size="sm" disabled={busy} onClick={() => void free(name)}>{t('delete.takeOut', { name })}</Button></p>)}
            {shown.trying.map(name => <p key={name}>{t('delete.trying', { name })}</p>)}
          </Notice>}
          <section aria-labelledby={`goes-${id}`}>
            <h3 id={`goes-${id}`}>{t('delete.goes')}</h3>
            <ul>{shown.removed.map((item, index) => <li key={index}>{described(item)}</li>)}
              {shown.answers > 0 && <li>{t('delete.answers', { count: shown.answers })}</li>}
              {shown.evaluations > 0 && <li>{t('delete.evaluations', { count: shown.evaluations })}</li>}</ul>
            <p className="muted">{t('delete.size', { files: shown.files, size: formatBytes(shown.bytes) })}{shown.working && <> {t('delete.working')}</>}</p>
          </section>
          {shown.kept.length > 0 && <section aria-labelledby={`stays-${id}`}>
            <h3 id={`stays-${id}`}>{t('delete.stays')}</h3>
            <ul>{shown.kept.map((item, index) => <li key={index}>{described(item)}<small>{reason(item)}</small></li>)}</ul>
          </section>}
          {yours && <Checkbox checked={source} disabled={busy} onChange={event => setSource(event.target.checked)} label={t('delete.source')} hint={t('delete.sourceHint')} />}
          <section aria-labelledby={`beyond-${id}`}>
            <h3 id={`beyond-${id}`}>{t('delete.beyond')}</h3>
            <ul>{shown.taught.length > 0 && <li>{t('delete.beyond.taught', { versions: shown.taught.join(', ') })}</li>}<li>{t('delete.beyond.backups')}</li>{shown.shared_copies > 0 && <li>{t('delete.beyond.shared')}</li>}<li>{t('delete.beyond.sent')}</li><li>{t('delete.beyond.history')}</li></ul>
          </section>
        </>}
      </div>}
    </Dialog>
  </div>;
}

/** A training has no name, so the server names it by its start in UTC. The person reads their own time. */
function called({ kind, name }: { kind: string; name: string }) {
  const at = kind === 'training' ? new Date(`${name.replace(' ', 'T')}Z`) : null;
  return at && !Number.isNaN(at.getTime()) ? at.toLocaleString(getLocale(), { dateStyle: 'medium', timeStyle: 'short' }) : name;
}

function described(item: DeletionItem) {
  const count = item.rows ?? item.steps ?? item.cases;
  return <span>{t(`delete.item.${item.kind}` as MessageKey, { name: called(item) })}{!!count && ` (${t(`delete.count.${item.kind}` as MessageKey, { count })})`}</span>;
}

/** Why something stays, with the name of what uses it. */
function reason(item: KeptItem) {
  if (item.reason === 'yours') return t('delete.why.yours');
  const users = item.used_by.map(user => { const kind = t(`delete.user.${USERS.includes(user.kind) ? user.kind : 'record'}` as MessageKey, { name: called(user) }); return user.name && user.kind !== 'training' ? t('delete.user.named', { kind, name: user.name }) : kind; });
  const some = users.slice(0, 3).join(', ');
  return users.length > 3 ? t('delete.why.usedMore', { users: some, more: users.length - 3 }) : t('delete.why.used', { users: some });
}
