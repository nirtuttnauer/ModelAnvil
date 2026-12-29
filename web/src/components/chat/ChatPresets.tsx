import { useEffect, useId, useState } from 'react';
import { BookmarkPlus, MoreHorizontal, RefreshCw, Sparkles, Trash2 } from 'lucide-react';
import { Button, Dialog, Menu, MenuSection, MultilineControl, Select, TextControl } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { ChatPreset, PresetSettings, STARTER_PRESETS, matchesPreset, presetSummary } from '../../api/chat-presets';
import { t } from '../../i18n';

/** Pick, save, update and delete named chat settings shared in the project. */
export function ChatPresets({ token, refreshKey, current, disabled, onApply, onError, onNotice }: {
  token: string; refreshKey?: number; current: PresetSettings; disabled?: boolean;
  onApply(preset: ChatPreset): void; onError(message: string): void; onNotice(message: string): void;
}) {
  const [presets, setPresets] = useState<ChatPreset[]>([]);
  const [selected, setSelected] = useState('');
  const [saveOpen, setSaveOpen] = useState(false);
  const [name, setName] = useState(''), [description, setDescription] = useState('');
  const [busy, setBusy] = useState(false);
  const formId = useId();
  useEffect(() => {
    const c = new AbortController();
    apiRequest<ChatPreset[]>('/api/v1/chat-presets/', token, { signal: c.signal }).then(value => { if (!c.signal.aborted) setPresets(value); }).catch(() => undefined);
    return () => c.abort();
  }, [token, refreshKey]);
  const active = presets.find(preset => preset.preset_id === selected);
  const edited = !!active && !matchesPreset(active, current);
  const matching = !active ? presets.find(preset => matchesPreset(preset, current)) : undefined;

  async function mutate<T>(work: () => Promise<T>): Promise<T | undefined> {
    setBusy(true);
    try { return await work(); } catch (e) { onError(errorMessage(e)); return undefined; } finally { setBusy(false); }
  }
  async function save(event: React.FormEvent) {
    event.preventDefault();
    const created = await mutate(() => apiRequest<ChatPreset>('/api/v1/chat-presets/', token, { method: 'POST', body: JSON.stringify({ name: name.trim(), description: description.trim(), ...current }) }));
    if (!created) return;
    setPresets(prior => [...prior, created].sort((a, b) => a.name.localeCompare(b.name))); setSelected(created.preset_id); setSaveOpen(false);
    onNotice(t('preset.saved', { name: created.name }));
  }
  async function update() {
    if (!active) return;
    const saved = await mutate(() => apiRequest<ChatPreset>(`/api/v1/chat-presets/${active.preset_id}/`, token, { method: 'PATCH', body: JSON.stringify(current) }));
    if (saved) { setPresets(prior => prior.map(p => p.preset_id === saved.preset_id ? saved : p)); onNotice(t('preset.updated', { name: saved.name })); }
  }
  async function remove() {
    if (!active) return;
    const done = await mutate(() => apiRequest(`/api/v1/chat-presets/${active.preset_id}/`, token, { method: 'DELETE' }));
    if (done !== undefined) { setPresets(prior => prior.filter(p => p.preset_id !== active.preset_id)); setSelected(''); onNotice(t('preset.deleted', { name: active.name })); }
  }
  async function addStarters() {
    const added = await mutate(async () => {
      const results: ChatPreset[] = [];
      for (const starter of STARTER_PRESETS.filter(s => !presets.some(p => p.name === s.name))) {
        results.push(await apiRequest<ChatPreset>('/api/v1/chat-presets/', token, { method: 'POST', body: JSON.stringify(starter) }));
      }
      return results;
    });
    if (added?.length) { setPresets(prior => [...prior, ...added].sort((a, b) => a.name.localeCompare(b.name))); onNotice(t('preset.startersAdded')); }
  }
  function choose(id: string) {
    setSelected(id);
    const preset = presets.find(p => p.preset_id === id);
    if (preset) { onApply(preset); onNotice(t('preset.using', { name: preset.name, summary: presetSummary(preset) })); }
  }

  return <div className="chat-presets">
    <Select className="chat-preset-select" aria-label={t('preset.label')} value={selected || matching?.preset_id || ''} disabled={disabled || busy} onChange={event => choose(event.target.value)}>
      <option value="">{presets.length ? t('preset.custom') : t('preset.none')}</option>
      {presets.map(preset => <option key={preset.preset_id} value={preset.preset_id}>{preset.name}{preset.preset_id === selected && edited ? ' (edited)' : ''}</option>)}
    </Select>
    <Button type="button" variant="quiet" icon aria-label={t('preset.saveAria')} title={t('preset.saveTitle')} disabled={disabled || busy}
      onClick={() => { setName(edited || !active ? '' : `${active.name} copy`); setDescription(''); setSaveOpen(true); }}><BookmarkPlus size={17} aria-hidden="true" /></Button>
    <Menu label={t('preset.actions')} icon={<MoreHorizontal size={17} aria-hidden="true" />}>
      <MenuSection>
        <Button type="button" variant="quiet" disabled={disabled || busy || !edited} onClick={() => void update()}><RefreshCw size={16} aria-hidden="true" />{active ? t('preset.updateNamed', { name: active.name }) : t('preset.update')}</Button>
        <Button type="button" variant="quiet" disabled={disabled || busy || !active} onClick={() => void remove()}><Trash2 size={16} aria-hidden="true" />{active ? t('preset.deleteNamed', { name: active.name }) : t('preset.delete')}</Button>
        <Button type="button" variant="quiet" disabled={disabled || busy || STARTER_PRESETS.every(s => presets.some(p => p.name === s.name))} onClick={() => void addStarters()}><Sparkles size={16} aria-hidden="true" />{t('preset.addStarters')}</Button>
      </MenuSection>
    </Menu>
    <Dialog title={t('preset.saveAs')} description={presetSummary(current)} open={saveOpen} onClose={() => setSaveOpen(false)}
      footer={<><Button type="button" disabled={busy} onClick={() => setSaveOpen(false)}>{t('common.cancel')}</Button><Button form={formId} type="submit" variant="primary" disabled={busy || !name.trim()}>{t('preset.save')}</Button></>}>
      <form id={formId} data-ui="form" onSubmit={save}>
        <TextControl label={t('preset.name')} required autoFocus maxLength={80} value={name} onChange={event => setName(event.target.value)} placeholder={t('preset.namePlaceholder')} />
        <MultilineControl label={t('preset.description')} rows={2} maxLength={240} value={description} onChange={event => setDescription(event.target.value)} placeholder={t('preset.descriptionPlaceholder')} />
        {current.system_prompt.trim() && <p className="muted chat-preset-prompt">{t('play.set.system')}: {current.system_prompt.length > 160 ? `${current.system_prompt.slice(0, 160)}…` : current.system_prompt}</p>}
        <p className="muted">{t('preset.note')}</p>
      </form>
    </Dialog>
  </div>;
}
