import { useEffect, useId, useRef, useState } from 'react';
import { Gauge } from 'lucide-react';
import { errorMessage } from '../../api/client';
import { busiestGpu, formatBytes, formatPercent, pressure } from '../../api/system-monitor';
import { systemSampleRead } from '../../api/shared-reads';
import { useShared } from '../shared/useShared';
import { InspectorPanel } from '../shared/InspectorPanel';
import { useFocusReturn } from '../primitives';
import { Button, Notice } from '../ui';
import './system-monitor.css';
import { t } from '../../i18n';

/** The open panel is live. The figures in the header only need to be about right. */
const OPEN_MS = 5000, CLOSED_MS = 15_000;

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
  // Null means that this account or installation has no monitor, so there is nothing more to ask.
  const { data, error: failure, refetch } = useShared({ ...systemSampleRead(token), refetchInterval: ({ state }) => state.data === null ? false : open ? OPEN_MS : CLOSED_MS });
  const sample = data ?? null, error = failure ? errorMessage(failure) : '';
  useEffect(() => {
    if (!open || !drawer.current) return;
    const element = drawer.current; element.show();
    return () => element.close();
  }, [open]);
  useFocusReturn(open, drawer);
  if (data === null) return null;
  const gpu = sample ? busiestGpu(sample.gpus) : null;
  const chips: [string, number | null][] = sample ? [['CPU', sample.cpu.percent], ['RAM', sample.memory.percent], ...(gpu ? [['GPU', gpu.memory_percent] as [string, number | null]] : [])] : [];
  return <>
    <Button type="button" variant="quiet" className="system-monitor-trigger" title={t('monitor.label')} aria-expanded={open} aria-controls={id} onClick={() => { if (!open) void refetch(); setOpen(!open); }}>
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
