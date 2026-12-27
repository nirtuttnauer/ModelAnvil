import { useEffect, useState } from 'react';
import { Download, LoaderCircle } from 'lucide-react';
import { Badge, Button, Notice } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import type { DesktopRuntime } from '../../api/guided-training';
import { offersTraining } from '../../api/first-run';
import './desktop-runtime.css';

const ENDPOINT = '/api/v1/desktop/training-runtime/';

/**
 * In the desktop app, offers to install the training runtime (PyTorch) that the
 * installer leaves out, and shows its progress. The app starts training on this
 * computer by itself once it is installed. Renders nothing on server installs, or where
 * training is not ready; the message above it says why.
 */
export function DesktopRuntimeSetup({ token, runtime, onChange }: { token: string; runtime?: DesktopRuntime; onChange?: () => void }) {
  const [current, setCurrent] = useState<DesktopRuntime | undefined>(runtime);
  const [error, setError] = useState('');
  const [starting, setStarting] = useState(false);
  useEffect(() => setCurrent(runtime), [runtime]);

  const installing = current?.state === 'installing';
  useEffect(() => {
    if (!installing) return;
    const timer = window.setInterval(() => {
      apiRequest<DesktopRuntime>(ENDPOINT, token).then(next => {
        setCurrent(next);
        if (next.state !== 'installing') onChange?.();
      }).catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(timer);
  }, [installing, token, onChange]);

  if (!offersTraining(current)) return null;

  async function install() {
    setStarting(true); setError('');
    try { setCurrent(await apiRequest<DesktopRuntime>(ENDPOINT, token, { method: 'POST', body: '{}' })); }
    catch (e) { setError(errorMessage(e)); }
    finally { setStarting(false); }
  }

  return <div className="desktop-runtime" data-state={current.state}>
    {installing
      ? <p role="status"><LoaderCircle size={16} className="feedback-spinner" aria-hidden="true" /> Downloading and installing the training runtime. You can keep working; training on this computer starts when it finishes.</p>
      : <div data-ui="actions">
          <Button type="button" variant="primary" onClick={() => void install()} disabled={starting}>
            <Download size={16} aria-hidden="true" /> {current.state === 'failed' ? 'Try the install again' : 'Install training runtime'}
          </Button>
          {current.untested && <Badge tone="caution">Untested</Badge>}
          <span className="muted">{current.detail}</span>
        </div>}
    {current.state === 'failed' && current.error && <Notice tone="error" as="p">{current.error}</Notice>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
  </div>;
}
