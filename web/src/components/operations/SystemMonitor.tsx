import { useEffect, useId, useRef, useState } from 'react';
import { Gauge } from 'lucide-react';
import { errorMessage } from '../../api/client';
import { busiestGpu, formatBytes, formatPercent, loadSystemSample, pressure, type SystemSample } from '../../api/system-monitor';
import { InspectorPanel } from '../shared/InspectorPanel';
import { useFocusReturn } from '../primitives';
import { Button, Notice } from '../ui';
import './system-monitor.css';
import { t } from '../../i18n';

const POLL_MS = 5000;

function Reading({ label, percent, detail }: { label: string; percent: number | null; detail: string }) {
  return <div className="system-monitor-reading" data-pressure={pressure(percent)}>
    <div className="system-monitor-reading-heading"><span>{label}</span><strong>{formatPercent(percent)}</strong></div>
    <meter aria-label={`${label} use`} min={0} max={100} low={85} high={95} optimum={0} value={percent ?? 0} />
    <p className="system-monitor-muted">{detail}</p>
  </div>;
}

/** Live CPU, memory, GPU memory and disk readings for the API host, always visible in the header. */
export function SystemMonitor({ token }: { token: string }) {
  const [open, setOpen] = useState(false), id = useId();
  const drawer = useRef<HTMLDialogElement>(null);
  const [sample, setSample] = useState<SystemSample | null>(null);
  const [available, setAvailable] = useState(true), [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController(); let pending = false;
    async function refresh() {
      if (pending) return; pending = true;
      try {
        const value = await loadSystemSample(token, controller.signal);
        if (controller.signal.aborted) return;
        if (value === null) { setAvailable(false); return; }
        setSample(value); setError('');
      } catch (e) { if (!controller.signal.aborted) setError(errorMessage(e)); }
      finally { pending = false; }
    }
    void refresh();
    const timer = window.setInterval(() => { if (document.visibilityState === 'visible') void refresh(); }, POLL_MS);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [token]);
  useEffect(() => {
    if (!open || !drawer.current) return;
    const element = drawer.current; element.show();
    return () => element.close();
  }, [open]);
  useFocusReturn(open, drawer);
  if (!available) return null;
  const gpu = sample ? busiestGpu(sample.gpus) : null;
  const chips: [string, number | null][] = sample ? [['CPU', sample.cpu.percent], ['RAM', sample.memory.percent], ...(gpu ? [['GPU', gpu.memory_percent] as [string, number | null]] : [])] : [];
  return <>
    <Button type="button" variant="quiet" className="system-monitor-trigger" title={t('monitor.label')} aria-expanded={open} aria-controls={id} onClick={() => setOpen(value => !value)}>
      <Gauge size={18} aria-hidden="true" /><span className="visually-hidden">{t('monitor.label')}</span>
      {chips.map(([label, percent]) => <span key={label} className="system-monitor-chip" data-pressure={pressure(percent)}>{label} {formatPercent(percent)}</span>)}
    </Button>
    {open && <dialog ref={drawer} className="system-monitor-drawer" id={id} aria-label="System monitor" onCancel={() => setOpen(false)}><InspectorPanel title="System monitor" eyebrow="This computer" closeLabel="Close system monitor" onClose={() => setOpen(false)}>
      <p className="system-monitor-muted">Live readings from the computer running ModelAnvil. Refreshes every 5 seconds.</p>
      {error && <Notice tone="error" role="alert">Could not refresh readings. {error}</Notice>}
      {!sample && !error && <p role="status">Reading system resources…</p>}
      {sample && <div className="system-monitor-readings">
        <Reading label="CPU" percent={sample.cpu.percent} detail={`${sample.cpu.logical_cores ?? 'Unknown'} logical cores${sample.cpu.load_average ? ` · load ${sample.cpu.load_average.join(' / ')}` : ''}`} />
        <Reading label="Memory" percent={sample.memory.percent} detail={`${formatBytes(sample.memory.used_bytes)} used of ${formatBytes(sample.memory.total_bytes)} · ${formatBytes(sample.memory.available_bytes)} available`} />
        {sample.gpus.map(device => <Reading key={device.id} label={`${device.name} (${device.id})`} percent={device.memory_percent}
          detail={`${device.memory_scope === 'shared_unified' ? 'Shared with system memory' : `${formatBytes(device.memory_used_bytes)} of ${formatBytes(device.memory_total_bytes)} GPU memory`}${device.utilization_percent == null ? '' : ` · ${Math.round(device.utilization_percent)}% busy`}`} />)}
        {!sample.gpus.length && <p className="system-monitor-muted">No GPU readings. NVIDIA and AMD GPUs appear when nvidia-smi or rocm-smi is installed.</p>}
        <Reading label={sample.disk.label} percent={sample.disk.percent} detail={`${formatBytes(sample.disk.free_bytes)} free of ${formatBytes(sample.disk.total_bytes)}`} />
      </div>}
    </InspectorPanel></dialog>}
  </>;
}
