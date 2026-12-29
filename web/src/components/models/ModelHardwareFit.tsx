import { t } from '../../i18n';
import { useEffect, useState } from 'react';
import { Cpu, CircleHelp, TriangleAlert, CheckCircle2 } from 'lucide-react';
import { formatMemory, memoryBytes, modelHardwareFit, type HardwareTarget, type ModelMemory } from '../../api/model-hardware';
import './model-hardware.css';

export function ModelHardwareFit({ memory, targets = [], compatible = true, reason, headingLevel = 4 }: {
  memory?: ModelMemory; targets?: HardwareTarget[]; compatible?: boolean; reason?: string; headingLevel?: 2 | 3 | 4;
}) {
  const Heading = headingLevel === 2 ? 'h2' : headingLevel === 3 ? 'h3' : 'h4';
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 5000); return () => clearInterval(timer); }, []);
  const fit = compatible ? modelHardwareFit(memory?.training, targets, Math.max(now, Date.now())) : { status: 'unsupported' as const, reason: reason || t('fit.why.unsupported') };
  const profile = memory?.training;
  const target = fit.target;
  const host = memoryBytes(target?.hostBytes);
  const required = memoryBytes(profile?.host_memory_bytes);
  const current = fit.status !== 'offline';
  const titles = { meets: t('fit.meets'), partial: t('fit.partial'), insufficient: t('fit.insufficient'), unknown: t('fit.unknown'), offline: t('fit.offline'), unsupported: t('fit.unsupported') };
  const Icon = fit.status === 'meets' ? CheckCircle2 : ['insufficient', 'unsupported'].includes(fit.status) ? TriangleAlert : CircleHelp;
  return <section className={`model-hardware model-hardware-${fit.status}`} aria-label={t('fit.label')}>
    <header><div><Cpu size={18} aria-hidden="true" /><Heading>{t('fit.title')}</Heading></div><span className="model-hardware-status" role="status"><Icon size={16} aria-hidden="true" />{titles[fit.status]}</span></header>
    <dl>
      {memoryBytes(memory?.weights_bytes) !== null && <div><dt>{t('fit.weights')}</dt><dd>{formatMemory(memory?.weights_bytes)}</dd></div>}
      {profile && <><div><dt>{t('fit.minHost')}</dt><dd>{formatMemory(profile.host_memory_bytes)}</dd></div>
        <div><dt>{t('fit.device')}</dt><dd>{profile.accelerator_backends.join(' / ').toUpperCase()}</dd></div>
        {profile.accelerator_memory_bytes > 0 && <div><dt>{t('fit.minAccelerator')}</dt><dd>{formatMemory(profile.accelerator_memory_bytes)}</dd></div>}</>}
      {target && <><div><dt>{t('fit.compared')}</dt><dd>{target.busy ? t('fit.busyName', { name: target.name }) : target.name}</dd></div>
        <div><dt>{t('fit.host')}</dt><dd>{current ? formatMemory(target.hostBytes) : t('fit.stale')}</dd></div>
        {profile && profile.accelerator_memory_bytes > 0 && <div><dt>{t('fit.accelerator')}</dt><dd>{current ? formatMemory(target.acceleratorBytes) : t('fit.unavailable')}</dd></div>}</>}
    </dl>
    {current && host !== null && required !== null && <div className="model-memory-meter"><meter min={0} max={host} value={Math.min(required, host)} aria-label={t('fit.meter')} /><span>{t('fit.share', { required: formatMemory(required), reported: formatMemory(host) })}</span></div>}
    <p>{fit.reason}</p>
    {target?.busy && <p>{t('fit.busyNote')}</p>}
    <p className="model-hardware-basis">{memoryBytes(memory?.weights_bytes) !== null ? `${t('fit.sizeNote')} ` : ''}{profile?.basis || t('fit.basis')}</p>
  </section>;
}
