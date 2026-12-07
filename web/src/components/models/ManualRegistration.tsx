import { useId, useState } from 'react';
import { Button, Disclosure, MultilineField, Select, TextControl } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { parseTasks, type ModelVersion } from '../../api/models';
import { ModelCapabilities } from '../ModelCapabilities';
import { t } from '../../i18n';

type Form = 'model' | 'cpu' | null;

/** Hand registration and the untrained CPU base, folded away under "Advanced". */
export function ManualRegistration({ token, versions, onRegistered, onRegisterTokenizer, onRegisterModelVersion }: {
  token: string; versions: ModelVersion[]; onRegistered(message: string): void; onRegisterTokenizer(): void; onRegisterModelVersion(): void;
}) {
  const descriptionId = useId();
  const [form, setForm] = useState<Form>(null);
  const [name, setName] = useState('');
  const [tasks, setTasks] = useState('text_generation, reasoning');
  const [description, setDescription] = useState('');
  const [cpuName, setCpuName] = useState('');
  const [cpuSeed, setCpuSeed] = useState('42');
  const [cpuProfile, setCpuProfile] = useState('cpu-character');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const ready = !!token.trim() && !submitting;
  function toggle(next: Form) { setForm(current => current === next ? null : next); setError(''); }
  async function registerModel(event: React.FormEvent) {
    event.preventDefault(); setSubmitting(true); setError('');
    try {
      await apiRequest('/api/v1/models/', token, { method: 'POST', body: JSON.stringify({ name: name.trim(), description: description.trim(), intended_tasks: parseTasks(tasks) }) });
      onRegistered(t('manual.modelRegistered', { name: name.trim() })); setForm(null); setName(''); setDescription('');
    } catch (e) { setError(errorMessage(e)); } finally { setSubmitting(false); }
  }
  async function initializeCpu(event: React.FormEvent) {
    event.preventDefault(); setSubmitting(true); setError('');
    try {
      const initialized = await apiRequest<{ execution_evidence?: { level: string } }>('/api/v1/model-versions/initialize-cpu/', token, { method: 'POST', body: JSON.stringify({ name: cpuName.trim(), seed: Number(cpuSeed), profile: cpuProfile }) });
      onRegistered(initialized.execution_evidence?.level === 'fixture' ? t('manual.demoCpu', { name: cpuName.trim() }) : t('manual.cpuInitialized', { name: cpuName.trim() }));
      setForm(null); setCpuName('');
    } catch (e) { setError(errorMessage(e)); } finally { setSubmitting(false); }
  }
  return <Disclosure summary={t('manual.advanced')} variant="card" className="models-advanced">
    <p className="muted">{t('manual.intro')}</p>
    <div data-ui="actions">
      <Button type="button" disabled={!ready} aria-expanded={form === 'model'} onClick={() => toggle('model')}>{t('manual.registerModel')}</Button>
      <Button type="button" disabled={!ready} onClick={onRegisterTokenizer}>{t('manual.registerTokenizer')}</Button>
      <Button type="button" disabled={!ready} onClick={onRegisterModelVersion}>{t('manual.registerVersion')}</Button>
      <Button type="button" disabled={!ready} aria-expanded={form === 'cpu'} onClick={() => toggle('cpu')}>{t('manual.initCpu')}</Button>
    </div>
    {error && <p className="error-text" role="alert">{error}</p>}
    {form === 'model' && <form data-ui="form" onSubmit={registerModel}>
      <div data-ui="field-grid">
        <TextControl label={t('manual.modelName')} required maxLength={200} value={name} onChange={event => setName(event.target.value)} autoFocus />
        <TextControl label={t('models.tasks')} hint={t('manual.tasksHint')} value={tasks} onChange={event => setTasks(event.target.value)} />
        <div data-ui="control" data-span="full"><label data-ui="control-label" htmlFor={descriptionId}>{t('manual.description')}</label><MultilineField id={descriptionId} rows={3} value={description} onChange={event => setDescription(event.target.value)} /></div>
      </div>
      <div data-ui="actions">
        <Button variant="primary" disabled={submitting || !name.trim()}>{submitting ? t('manual.registering') : t('manual.saveModel')}</Button>
        <Button type="button" disabled={submitting} onClick={() => setForm(null)}>{t('common.cancel')}</Button>
      </div>
    </form>}
    {form === 'cpu' && <form data-ui="form" onSubmit={initializeCpu}>
      <div data-ui="field-grid">
        <TextControl label={t('manual.cpuName')} required maxLength={180} value={cpuName} onChange={event => setCpuName(event.target.value)} autoFocus />
        <Select label={t('manual.cpuProfile')} value={cpuProfile} onChange={event => setCpuProfile(event.target.value)}
          options={[{ value: 'cpu-character', label: t('manual.profileCharacter') }, { value: 'cpu-transformer', label: t('manual.profileTransformer') }]} />
        <TextControl label={t('manual.seed')} required type="number" min="0" max="2147483647" value={cpuSeed} onChange={event => setCpuSeed(event.target.value)} />
      </div>
      <p className="muted">{t('manual.cpuHint')}</p>
      <div data-ui="actions">
        <Button variant="primary" disabled={submitting || !cpuName.trim()}>{submitting ? t('manual.initializing') : t('manual.createCpu')}</Button>
        <Button type="button" disabled={submitting} onClick={() => setForm(null)}>{t('common.cancel')}</Button>
      </div>
    </form>}
    <Disclosure summary={t('manual.compatibility')} variant="quiet"><ModelCapabilities versions={versions} /></Disclosure>
  </Disclosure>;
}
