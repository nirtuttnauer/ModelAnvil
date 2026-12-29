import { useState } from 'react';
import { Trash2 } from 'lucide-react';
import { Button, Disclosure, Notice, TextControl } from '../ui';
import { projectDeletion, type ProjectList } from '../../api/deletion';
import { formatBytes } from '../../api/system-monitor';
import { getLocale, t, type MessageKey } from '../../i18n';
import { DeletionDialog } from './DeletionDialog';
import { useDeletion } from './useDeletion';
import { userText } from './users';

/** Owners only: delete the open project with everything in it, after its list was shown and its name typed. */
export function DeleteProject({ token, id, name, onDeleted }: { token: string; id: string; name: string; onDeleted(id: string): void }) {
  const [open, setOpen] = useState(false);
  const [typed, setTyped] = useState('');
  // Asked for the whole organization: once the project is gone, it can no longer be the selected one.
  const deletion = useDeletion<ProjectList>({ token, path: projectDeletion(id), scope: 'organization', open });
  const { shown, progress, busy } = deletion;
  function close() { setOpen(false); setTyped(''); if (progress) onDeleted(id); else deletion.reset(); }
  const stuck = !!shown && (shown.only_one || shown.needed.length > 0);
  return <Disclosure summary={t('delete.project.title')}>
    <p className="muted">{t('delete.project.lead', { name })}</p>
    <div data-ui="actions"><Button type="button" onClick={() => setOpen(true)}><Trash2 size={16} aria-hidden="true" />{t('delete.project.open')}</Button></div>
    <DeletionDialog open={open} name={name} deletion={deletion} answers={{ name: typed }} onClose={close}
      blocked={!!shown && (stuck || typed.trim() !== shown.name.trim())}
      done={({ summary }) => t('delete.project.done', { files: summary.files ?? 0 })}>
      {shown => <>
        {shown.only_one && <Notice tone="error">{t('delete.project.onlyOne')}</Notice>}
        {shown.needed.length > 0 && <Notice tone="error"><p>{t('delete.project.needed')}</p><ul>{shown.needed.map((user, index) => <li key={index}>{userText(user)}</li>)}</ul></Notice>}
        {shown.live.length > 0 && <Notice tone="caution">{t('delete.project.live', { names: shown.live.join(', ') })}</Notice>}
        <section aria-labelledby={`goes-${id}`}>
          <h3 id={`goes-${id}`}>{t('delete.goes')}</h3>
          <ul>{shown.kinds.map(({ kind, count }) => <li key={kind}>{t('kept.goesItem', { kind: t(`kept.kind.${kind}` as MessageKey), count: count.toLocaleString(getLocale()) })}</li>)}
            {!shown.kinds.length && <li>{t('delete.project.empty')}</li>}</ul>
          <p className="muted">{t('delete.size', { files: shown.files, size: formatBytes(shown.bytes) })}{shown.keys > 0 && <> {t('delete.project.keys', { count: shown.keys })}</>}{shown.working > 0 && <> {t('delete.project.working')}</>}</p>
        </section>
        <section aria-labelledby={`beyond-${id}`}>
          <h3 id={`beyond-${id}`}>{t('delete.beyond')}</h3>
          <ul><li>{t('delete.project.others')}</li><li>{t('delete.beyond.backups')}</li><li>{t('delete.beyond.sent')}</li><li>{t('delete.beyond.history')}</li></ul>
        </section>
        {!stuck && <TextControl label={t('delete.project.type', { name: shown.name })} value={typed} disabled={busy} autoComplete="off" onChange={event => setTyped(event.target.value)} />}
      </>}
    </DeletionDialog>
  </Disclosure>;
}
