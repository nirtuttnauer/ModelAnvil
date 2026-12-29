import { useState, type FormEvent } from 'react';
import { PenLine } from 'lucide-react';
import { errorMessage } from '../../api/client';
import { renameBuiltModel, type BuiltModelDetail } from '../../api/built-models';
import { t } from '../../i18n';
import { Button, Notice, TextControl } from '../ui';

/** Changes the name people see. The name apps call is another one and stays, which the hint says before anything is saved. */
export function RenameModel({ model, token, onRenamed }: { model: BuiltModelDetail; token: string; onRenamed(model: BuiltModelDetail): void }) {
  const [name, setName] = useState<string | null>(null), [busy, setBusy] = useState(false), [error, setError] = useState('');
  if (name === null) return <Button type="button" size="sm" variant="quiet" onClick={() => { setName(model.name); setError(''); }}><PenLine size={14} aria-hidden="true" />{t('built.rename')}</Button>;
  const wanted = name.trim();
  async function save(event: FormEvent) {
    event.preventDefault();
    if (wanted === model.name) { setName(null); return; }
    setBusy(true); setError('');
    try { onRenamed(await renameBuiltModel(token, model.model_id, wanted)); setName(null); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  return <form className="model-rename" onSubmit={event => void save(event)}>
    <TextControl label={t('built.rename.label')} hint={t('built.rename.hint', { name: model.app_name })} value={name} maxLength={80} required autoFocus dir="auto" disabled={busy}
      onChange={event => setName(event.target.value)} onKeyDown={event => { if (event.key === 'Escape') setName(null); }} />
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div data-ui="actions">
      <Button type="submit" size="sm" variant="primary" disabled={busy || !wanted}>{t('built.rename.save')}</Button>
      <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => setName(null)}>{t('common.cancel')}</Button>
    </div>
  </form>;
}
