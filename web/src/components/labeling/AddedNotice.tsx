import { useEffect } from 'react';
import { Button, Notice } from '../ui';
import { whyKey, type Added } from '../../api/labeling';
import { t, tp } from '../../i18n';

/** What came in, what was already there, and what was left out and why. */
export function AddedNotice({ added, onClose }: { added: Added; onClose: () => void }) {
  const why = (text: string) => { const key = whyKey(text); return key ? t(key) : text; };
  const quiet = !added.refused.length;
  // Good news leaves by itself. A file that was left out waits until someone has read why.
  useEffect(() => { if (!quiet) return; const timer = setTimeout(onClose, 8000); return () => clearTimeout(timer); }, [quiet, onClose]);
  return <Notice tone={added.refused.length ? 'caution' : 'success'} role="status"><p>{tp('label.added', added.added)}{added.repeated > 0 && ` ${tp('label.repeated', added.repeated)}`}{added.column && ` ${t('label.column', { column: added.column })}`}</p>
    {added.refused.length > 0 && <ul className="label-lines">{added.refused.map((one, index) => <li key={index}><strong>{one.name}</strong> <span>{why(one.why)}</span></li>)}</ul>}
    <Button type="button" size="sm" onClick={onClose}>{t('common.close')}</Button></Notice>;
}
