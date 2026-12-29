import { useEffect, useState } from 'react';
import { Download, LoaderCircle } from 'lucide-react';
import { Button, CommandLine, Notice } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import type { StarterModel } from '../../api/guided-training';
import { getLocale, t } from '../../i18n';
import './desktop-runtime.css';

const ALLOW_COMMAND = 'MODELANVIL_PUBLIC_MODEL_DOWNLOADS=1 python manage.py run_local';

/** "3.4 GB" or "269 MB", with the reader's decimal mark. */
function size(bytes: number): string {
  const [value, unit] = bytes >= 1e9 ? [bytes / 1e9, 'GB'] : [bytes / 1e6, 'MB'];
  return `${value.toLocaleString(getLocale(), { maximumFractionDigits: unit === 'GB' ? 1 : 0 })}\u00a0${unit}`;
}

/** Asks the owner once for the starter model's download, and shows that it is on its way. The training service does the rest. */
export function StarterModelSetup({ token, starter }: { token: string; starter: StarterModel }) {
  const [current, setCurrent] = useState(starter);
  const [error, setError] = useState('');
  const [asking, setAsking] = useState(false);
  useEffect(() => setCurrent(starter), [starter]);
  const facts = { name: current.repo_id.split('/').at(-1) ?? current.repo_id, size: size(current.bytes) };

  async function allow() {
    setAsking(true); setError('');
    try { setCurrent(await apiRequest<StarterModel>('/api/v1/fine-tuning/starter-model/', token, { method: 'POST', body: '{}' })); }
    catch (e) { setError(errorMessage(e)); }
    finally { setAsking(false); }
  }

  if (current.state === 'downloading') return <div className="desktop-runtime">
    <p role="status"><LoaderCircle size={16} className="feedback-spinner" aria-hidden="true" /> <span>{t('starter.downloading', facts)}</span></p>
  </div>;
  return <div className="desktop-runtime">
    <p>{t('starter.needed')}</p>
    {current.state === 'offline' ? <Notice tone="caution" as="p">{t('starter.offline')}</Notice> : <>
      <p className="muted">{t('starter.facts', facts)}</p>
      {current.state === 'needed' && current.can_allow
        ? <div data-ui="actions"><Button type="button" variant="primary" disabled={asking} onClick={() => void allow()}><Download size={16} aria-hidden="true" /> {t('starter.allow')}</Button></div>
        : <><p>{t('starter.operator')}</p><CommandLine command={ALLOW_COMMAND} /></>}
    </>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
  </div>;
}
