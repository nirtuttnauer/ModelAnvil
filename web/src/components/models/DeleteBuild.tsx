import { useState } from 'react';
import { Trash2 } from 'lucide-react';
import { Button, Checkbox, Notice } from '../ui';
import { deletionPath, type BuildSummary, type DeletionItem, type DeletionPreview, type KeptItem } from '../../api/model-builds';
import { removeDeployment } from '../../api/deployments';
import { BUILDS_CHANGED } from '../../api/build-notices';
import { formatBytes } from '../../api/system-monitor';
import { t, type MessageKey } from '../../i18n';
import { DeletionDialog } from '../deletion/DeletionDialog';
import { useDeletion } from '../deletion/useDeletion';
import { called, userText } from '../deletion/users';

/** Delete a build with everything it made: first the list of what goes and what stays, then the deletion until it is finished. */
export function DeleteBuild({ token, build, onDeleted }: { token: string; build: Pick<BuildSummary, 'build_id' | 'name' | 'deleting'>; onDeleted?(): void }) {
  const [open, setOpen] = useState(false);
  const [source, setSource] = useState(false);
  const id = build.build_id;
  const deletion = useDeletion<DeletionPreview>({ token, path: deletionPath(id), query: source ? '?source=1' : '', open });
  const { shown, progress, busy, act } = deletion;
  function close() {
    setOpen(false);
    if (progress?.state === 'done') { window.dispatchEvent(new Event(BUILDS_CHANGED)); onDeleted?.(); } else deletion.reset();
  }

  const used = !!shown && (shown.serving.length > 0 || shown.trying.length > 0);
  const held = !!shown && !shown.removed.some(item => item.kind === 'build'); // something needs the build itself, so nothing can go
  const yours = shown?.with_source || shown?.kept.some(item => item.reason === 'yours');
  return <div className="build-delete">
    <Button type="button" variant="quiet" size="sm" onClick={() => setOpen(true)}><Trash2 size={16} aria-hidden="true" />{t(build.deleting ? 'delete.follow' : 'delete.open')}</Button>
    <DeletionDialog open={open} name={build.name} deletion={deletion} blocked={used || held} answers={{ source }} onClose={close}
      done={({ summary }) => t('delete.done', { files: summary.files ?? 0 })}>
      {shown => <>
        {used && !held && <Notice tone="error">
          {shown.serving.map(name => <p key={name}>{t('delete.inUse', { name })}{' '}
            <Button type="button" size="sm" disabled={busy} onClick={() => void act(() => removeDeployment(token, name))}>{t('delete.takeOut', { name })}</Button></p>)}
          {shown.trying.map(name => <p key={name}>{t('delete.trying', { name })}</p>)}
        </Notice>}
        {held && <Notice tone="error">{t('delete.held')}</Notice>}
        {!held && <section aria-labelledby={`goes-${id}`}>
          <h3 id={`goes-${id}`}>{t('delete.goes')}</h3>
          <ul>{shown.removed.map((item, index) => <li key={index}>{described(item)}</li>)}
            {shown.answers > 0 && <li>{t('delete.answers', { count: shown.answers })}</li>}
            {shown.evaluations > 0 && <li>{t('delete.evaluations', { count: shown.evaluations })}</li>}</ul>
          <p className="muted">{t('delete.size', { files: shown.files, size: formatBytes(shown.bytes) })}{shown.working && <> {t('delete.working')}</>}</p>
        </section>}
        {shown.kept.length > 0 && <section aria-labelledby={`stays-${id}`}>
          <h3 id={`stays-${id}`}>{t('delete.stays')}</h3>
          <ul>{shown.kept.filter(item => !held || item.kind === 'build').map((item, index) => <li key={index}>{described(item)}<small>{reason(item)}</small></li>)}</ul>
        </section>}
        {yours && !held && <Checkbox checked={source} disabled={busy} onChange={event => setSource(event.target.checked)} label={t('delete.source')} hint={t('delete.sourceHint')} />}
        {!held && <section aria-labelledby={`beyond-${id}`}>
          <h3 id={`beyond-${id}`}>{t('delete.beyond')}</h3>
          <ul>{shown.taught.length > 0 && <li>{t('delete.beyond.taught', { versions: shown.taught.join(', ') })}</li>}<li>{t('delete.beyond.backups')}</li>{shown.shared_copies > 0 && <li>{t('delete.beyond.shared')}</li>}<li>{t('delete.beyond.sent')}</li><li>{t('delete.beyond.history')}</li></ul>
        </section>}
      </>}
    </DeletionDialog>
  </div>;
}

function described(item: DeletionItem) {
  const count = item.rows ?? item.steps ?? item.cases;
  return <span>{t(`delete.item.${item.kind}` as MessageKey, { name: called(item) })}{!!count && ` (${t(`delete.count.${item.kind}` as MessageKey, { count })})`}</span>;
}

/** Why something stays, with the name of what uses it. */
function reason(item: KeptItem) {
  if (item.reason === 'yours') return t('delete.why.yours');
  const users = item.used_by.map(userText);
  const some = users.slice(0, 3).join(', ');
  return users.length > 3 ? t('delete.why.usedMore', { users: some, more: users.length - 3 }) : t('delete.why.used', { users: some });
}
