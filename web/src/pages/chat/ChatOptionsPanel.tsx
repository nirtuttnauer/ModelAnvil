import { shownModel } from '../../api/model-names';
import type { LocalModel } from '../../api/inference';
import { t } from '../../i18n';
import { SavedConversations } from '../../components/chat/SavedConversations';
import { Disclosure, MultilineField, Select, TextControl } from '../../components/ui';
import { deviceOptions } from './format';
import type { Conversation } from './types';

export interface ChatSettings { compare: string; device: string; compareDevice: string; promptFormat: string; maxTokens: number; temperature: number; seed: number; system: string }
export interface ChatSettingsChange {
  compare(value: string): void; device(value: string): void; compareDevice(value: string): void; promptFormat(value: string): void;
  maxTokens(value: number): void; temperature(value: number): void; seed(value: number): void; system(value: string): void;
}

/** Saved conversations plus the generation settings shared by chat and comparison. */
export function ChatOptionsPanel({ id, systemId, templateId, conversations, conversation, historyOpen, onToggleHistory, onSelectConversation, locked, busy, baseComparison,
  model, models, selectedModel, devices, comparisonDevices, settings, maxOutputTokens, onChange }: {
  id: string; systemId: string; templateId: string;
  conversations: Conversation[]; conversation: Conversation | null; historyOpen: boolean;
  onToggleHistory(open: boolean): void; onSelectConversation(conversationId: string): void;
  locked: boolean; busy: boolean; baseComparison: boolean;
  model: string; models: LocalModel[]; selectedModel?: LocalModel;
  devices: string[]; comparisonDevices: string[];
  settings: ChatSettings; maxOutputTokens: number; onChange: ChatSettingsChange;
}) {
  return <div className="chat-options" id={id}>
    <SavedConversations conversations={conversations} selectedId={conversation?.conversation_id || ''} locked={locked} open={historyOpen} onToggle={onToggleHistory}
      onSelect={onSelectConversation} />
    <Disclosure summary={t('chat.generationSettings')} variant="quiet">
      <div data-ui="field-grid" className="chat-settings-grid">
        {!baseComparison && <Select label={t('play.set.compare')} value={settings.compare} disabled={busy} onChange={event => onChange.compare(event.target.value)}>
          <option value="">{t('play.set.single')}</option>{models.filter(m => m.id !== model).map(m => <option key={m.id} value={m.id}>{shownModel(m)}</option>)}
        </Select>}
        <Select label={t('play.set.device')} value={settings.device} disabled={busy} onChange={event => onChange.device(event.target.value)} options={deviceOptions(devices)} />
        {settings.compare && <Select label={t('play.set.compareDevice')} value={settings.compareDevice} disabled={busy} onChange={event => onChange.compareDevice(event.target.value)} options={deviceOptions(comparisonDevices)} />}
        <Select label={t('play.set.format')} value={settings.promptFormat} disabled={busy} onChange={event => onChange.promptFormat(event.target.value)}
          options={[{ value: 'model', label: t('play.set.format.model') }, { value: 'plain', label: t('play.set.format.plain') }, { value: 'chatml', label: t('play.set.format.chatml') }]} />
        <TextControl label={t('play.set.tokens')} type="number" value={settings.maxTokens} min={1} max={maxOutputTokens} disabled={busy} onChange={event => onChange.maxTokens(Number(event.target.value))} />
        <TextControl label={t('play.set.temperature')} type="number" value={settings.temperature} min={0} max={2} step={0.1} disabled={busy} onChange={event => onChange.temperature(Number(event.target.value))} />
        <TextControl label={t('play.set.seed')} type="number" value={settings.seed} min={0} max={2147483647} disabled={busy} onChange={event => onChange.seed(Number(event.target.value))} />
        <div data-ui="control" data-span="full"><label data-ui="control-label" htmlFor={systemId}>{t('play.set.system')}</label><MultilineField id={systemId} rows={2} value={settings.system} maxLength={8000} disabled={busy} onChange={event => onChange.system(event.target.value)} placeholder={t('play.set.systemNeeds')} /></div>
      </div>
      {selectedModel && <p className="muted">{t('play.set.limits', { context: selectedModel.context_limit?.toLocaleString() ?? t('common.notReported'), output: selectedModel.max_tokens ?? 256 })}</p>}
      <Disclosure summary={t('play.set.details')} variant="quiet">
        <div data-ui="control"><label data-ui="control-label" htmlFor={templateId}>{t('play.set.template')}</label><MultilineField id={templateId} readOnly rows={3} value={selectedModel?.chat_template || t('play.set.noTemplate')} /></div>
        <p className="muted">{t('play.set.templateNote')}</p>
      </Disclosure>
    </Disclosure>
  </div>;
}
