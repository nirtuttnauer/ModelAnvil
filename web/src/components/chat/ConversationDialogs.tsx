import { t } from '../../i18n';
import { useId } from 'react';
import { Button, Dialog, TextControl } from '../ui';

/** Rename and delete dialogs for the selected conversation. */
export function ConversationDialogs({ title, busy, renameOpen, renameTitle, deleteOpen, onRenameTitle, onRename, onCloseRename, onDelete, onCloseDelete }: {
  title?: string; busy: boolean; renameOpen: boolean; renameTitle: string; deleteOpen: boolean;
  onRenameTitle(value: string): void; onRename(event: React.FormEvent): void; onCloseRename(): void; onDelete(): void; onCloseDelete(): void;
}) {
  const renameFormId = useId();
  return <>
    <Dialog title={t('play.rename.title')} open={renameOpen} onClose={onCloseRename}
      footer={<><Button type="button" disabled={busy} onClick={onCloseRename}>{t('chat.cancel')}</Button><Button form={renameFormId} type="submit" variant="primary" disabled={busy || !renameTitle.trim()}>{t('play.rename.do')}</Button></>}>
      <form id={renameFormId} data-ui="form" onSubmit={onRename}><TextControl label={t('play.rename.field')} maxLength={180} value={renameTitle} onChange={event => onRenameTitle(event.target.value)} disabled={busy} required autoFocus /></form>
    </Dialog>
    <Dialog title={t('play.delete.title')} description={title ? t('play.delete.ask', { title }) : undefined} open={deleteOpen} onClose={onCloseDelete}
      footer={<><Button type="button" disabled={busy} onClick={onCloseDelete}>{t('play.delete.keep')}</Button><Button type="button" variant="primary" disabled={busy} onClick={onDelete}>{t('play.delete.title')}</Button></>}>
      <p className="muted">{t('play.delete.note')}</p>
    </Dialog>
  </>;
}
