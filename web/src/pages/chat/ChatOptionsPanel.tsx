import { isBaseCompletionModel, modelDisplayName } from '../../api/chat-input';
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
  model, models, selectedModel, devices, comparisonDevices, settings, maxOutputTokens, onChange, token }: {
  id: string; systemId: string; templateId: string;
  conversations: Conversation[]; conversation: Conversation | null; historyOpen: boolean;
  onToggleHistory(open: boolean): void; onSelectConversation(conversationId: string): void;
  locked: boolean; busy: boolean; baseComparison: boolean;
  model: string; models: LocalModel[]; selectedModel?: LocalModel;
  devices: string[]; comparisonDevices: string[];
  settings: ChatSettings; maxOutputTokens: number; onChange: ChatSettingsChange; token?: string;
}) {
  const baseCompletion = isBaseCompletionModel(selectedModel);
  return <div className="chat-options" id={id}>
    <SavedConversations conversations={conversations} selectedId={conversation?.conversation_id || ''} locked={locked} open={historyOpen} onToggle={onToggleHistory}
      onSelect={onSelectConversation} token={token} />
    <Disclosure summary={t('chat.generationSettings')} variant="quiet">
      <div data-ui="field-grid" className="chat-settings-grid">
        {!baseComparison && <Select label="Compare with" value={settings.compare} disabled={busy} onChange={event => onChange.compare(event.target.value)}>
          <option value="">Single model</option>{models.filter(m => m.id !== model).map(m => <option key={m.id} value={m.id}>{modelDisplayName(m.name)}</option>)}
        </Select>}
        <Select label="Device" value={settings.device} disabled={busy} onChange={event => onChange.device(event.target.value)} options={deviceOptions(devices)} />
        {settings.compare && <Select label="Comparison device" value={settings.compareDevice} disabled={busy} onChange={event => onChange.compareDevice(event.target.value)} options={deviceOptions(comparisonDevices)} />}
        <Select label="Prompt formatting" value={settings.promptFormat} disabled={busy} onChange={event => onChange.promptFormat(event.target.value)}
          options={[{ value: 'model', label: 'Imported model template' }, { value: 'plain', label: 'Plain text (one user prompt)' }, { value: 'chatml', label: 'ChatML override' }]} />
        <TextControl label="Output tokens" type="number" value={settings.maxTokens} min={1} max={maxOutputTokens} disabled={busy} onChange={event => onChange.maxTokens(Number(event.target.value))} />
        <TextControl label="Temperature" type="number" value={settings.temperature} min={0} max={2} step={0.1} disabled={busy} onChange={event => onChange.temperature(Number(event.target.value))} />
        <TextControl label="Seed" type="number" value={settings.seed} min={0} max={2147483647} disabled={busy} onChange={event => onChange.seed(Number(event.target.value))} />
        <div data-ui="control" data-span="full"><label data-ui="control-label" htmlFor={systemId}>System prompt</label><MultilineField id={systemId} rows={2} value={settings.system} maxLength={8000} disabled={busy} onChange={event => onChange.system(event.target.value)} placeholder="Requires a model with a chat template" /></div>
      </div>
      {baseCompletion && <p className="muted">Base completion model: plain text sends only your latest prompt, without a system prompt, and the model continues it. Temperature 0 tends to repeat; start above 0 for varied continuations.</p>}
      {selectedModel && <p className="muted">Context {selectedModel.context_limit?.toLocaleString() ?? 'not reported'} · output ≤{selectedModel.max_tokens ?? 256} tokens.</p>}
      <Disclosure summary="Model details" variant="quiet">
        <div data-ui="control"><label data-ui="control-label" htmlFor={templateId}>Chat template</label><MultilineField id={templateId} readOnly rows={3} value={selectedModel?.chat_template || 'No chat template: this is a base completion model.'} /></div>
        <p className="muted">{baseCompletion ? 'It continues text rather than following chat turns. Comparisons use the same input and settings.' : 'Base models without a chat template accept one user prompt. Comparisons use the same input and settings.'}</p>
      </Disclosure>
    </Disclosure>
  </div>;
}
