import type { ReactNode } from 'react';
import { Trash2 } from 'lucide-react';
import { Button, Dialog, Notice } from '../ui';
import type { DeletionProgress, Listed } from '../../api/deletion';
import { t } from '../../i18n';
import type { useDeletion } from './useDeletion';
import './deletion.css';

/** The dialog every deletion shares: a list and one button, then the progress. ``children`` draws the list. */
export function DeletionDialog<L extends Listed>({ open, name, deletion, blocked, answers, done, onClose, children }: {
  open: boolean; name: string; deletion: ReturnType<typeof useDeletion<L>>; blocked?: boolean; answers?: Record<string, unknown>;
  done(progress: DeletionProgress): string; onClose(): void; children(shown: L): ReactNode;
}) {
  const { progress, shown, moving, error, changed, busy, remove } = deletion;
  const finished = progress?.state === 'done';
  return <Dialog open={open} onClose={onClose} size="lg" title={t(finished ? 'delete.doneTitle' : 'delete.title', { name })}
    footer={shown ? <><Button type="button" variant="quiet" onClick={onClose}>{t('common.cancel')}</Button>
      <Button type="button" variant="primary" disabled={busy || blocked} onClick={() => void remove(answers)}><Trash2 size={16} aria-hidden="true" />{t('delete.confirm')}</Button></>
      : <>{moving && progress?.error && <Button type="button" variant="primary" disabled={busy} onClick={() => void remove(answers)}>{t('common.tryAgain')}</Button>}
        <Button type="button" variant={finished ? 'primary' : 'quiet'} onClick={onClose}>{t('common.close')}</Button></>}>
    {open && <div className="deletion" aria-busy={busy || moving || !(progress || shown)}>
      {error && <Notice tone="error" role="alert">{error}</Notice>}
      {!progress && !shown && !error && <p role="status" className="muted">{t('delete.looking')}</p>}
      {progress && <div role="status">
        {finished ? <p>{done(progress)}</p>
          : progress.error ? <Notice tone="caution">{t('delete.stopped')}</Notice>
          : <p>{progress.state === 'files' ? t('delete.files', { files: progress.files_left }) : t('delete.stopping')}</p>}
        {moving && <p className="muted">{t('delete.leave')}</p>}
      </div>}
      {shown && <>
        <Notice tone="caution"><p><strong>{t('delete.forever')}</strong> {t('delete.foreverMore')}</p></Notice>
        {changed && <Notice tone="info" role="alert">{t('delete.changed')}</Notice>}
        {children(shown)}
      </>}
    </div>}
  </Dialog>;
}
