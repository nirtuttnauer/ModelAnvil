import { useState } from 'react';
import { Trash2 } from 'lucide-react';
import { Button, Checkbox, Notice } from '../ui';
import { datasetDeletion, type DatasetList } from '../../api/deletion';
import { formatBytes } from '../../api/system-monitor';
import { t } from '../../i18n';
import { DeletionDialog } from './DeletionDialog';
import { useDeletion } from './useDeletion';
import { userText } from './users';

/** Delete a dataset with its versions and files. Work that still needs it blocks that; models that learned from it are the person's choice. */
export function DeleteDataset({ token, id, name, onDeleted }: { token: string; id: string; name: string; onDeleted(): void }) {
  const [open, setOpen] = useState(false);
  const [stay, setStay] = useState(false);
  const deletion = useDeletion<DatasetList>({ token, path: datasetDeletion(id), open });
  const { shown, progress, busy } = deletion;
  function close() { setOpen(false); setStay(false); if (progress?.state === 'done') onDeleted(); else deletion.reset(); }
  const label = t('delete.dataset.open', { name });
  return <>
    <Button type="button" variant="quiet" size="sm" icon aria-label={label} title={label} onClick={() => setOpen(true)}><Trash2 size={16} aria-hidden="true" /></Button>
    <DeletionDialog open={open} name={name} deletion={deletion} answers={{ models_stay: stay }} onClose={close}
      blocked={!!shown && (shown.needed.length > 0 || (shown.learned.length > 0 && !stay))}
      done={({ summary }) => t('delete.dataset.done', { files: summary.files ?? 0 })}>
      {shown => <>
        {shown.needed.length > 0 && <Notice tone="error"><p>{t('delete.dataset.needed')}</p><ul>{shown.needed.map((user, index) => <li key={index}>{userText(user)}</li>)}</ul></Notice>}
        <section aria-labelledby={`goes-${id}`}>
          <h3 id={`goes-${id}`}>{t('delete.goes')}</h3>
          <ul><li>{t('delete.dataset.versions', { count: shown.versions })}</li><li>{t('delete.dataset.rows', { count: shown.rows })}</li></ul>
          <p className="muted">{t('delete.size', { files: shown.files, size: formatBytes(shown.bytes) })}</p>
        </section>
        {shown.learned.length > 0 && <section aria-labelledby={`learned-${id}`}>
          <h3 id={`learned-${id}`}>{t('delete.dataset.learned')}</h3>
          <ul>{shown.learned.map((user, index) => <li key={index}>{userText(user)}</li>)}</ul>
          <p>{t('delete.dataset.learnedMore')}</p>
          <Checkbox checked={stay} disabled={busy} onChange={event => setStay(event.target.checked)} label={t('delete.dataset.stay')} hint={t('delete.dataset.stayHint')} />
        </section>}
        <section aria-labelledby={`beyond-${id}`}>
          <h3 id={`beyond-${id}`}>{t('delete.beyond')}</h3>
          <ul><li>{t('delete.beyond.backups')}</li><li>{t('delete.beyond.sent')}</li><li>{t('delete.beyond.history')}</li></ul>
        </section>
      </>}
    </DeletionDialog>
  </>;
}
