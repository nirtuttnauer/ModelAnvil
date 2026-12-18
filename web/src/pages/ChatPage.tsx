import { announce, Button, Field, LinkButton, Menu, MenuSection, SegmentedControl, Select } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { ContextTip } from '../components/shared/ContextTip';
import { ConversationDialogs } from '../components/chat/ConversationDialogs';
import { ToolsChat } from './ToolsChat';
import { ResearchChat } from './ResearchChat';
import { extractDocument, questionText } from '../components/chat/ChatAttachments';
import { CONVERSATION_CHARACTER_LIMIT, ChatAttachment, composeMessage, estimateTokens, fitAttachments, formatCount } from '../api/chat-attachments';
import { addVersion, chooseVersion, readBranches } from '../api/chat-branches';
import { ChatPresets } from '../components/chat/ChatPresets';
import { fitPreset } from '../api/chat-presets';
import { ExampleDraft, SaveExampleDialog } from '../components/chat/SaveExample';
import { type FailureDraft, ReportFailureDialog } from '../components/chat/ReportFailure';
import { newTiming, recordChunk } from '../api/generation-stats';
import { conversationMarkdown } from '../api/conversation-export';
import { composerModelSummary, defaultTemperature, promptSuggestions, isBaseCompletionModel, modelDefaults, modelDisplayName, referenceInputError } from '../api/chat-input';
import { matchedBaseModel, modelProvenance, promptMessages, sharedOutputLimit, trainedChatModels } from '../api/chat-comparison';
import { resourceHash } from '../api/resource-routes';
import { allResources } from '../api/resources';
import { useResourceHandoff } from '../components/shared/ResourceHandoff';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { CircleHelp, Download, FileText, MoreHorizontal, Pencil, Plus, SlidersHorizontal, Trash2 } from 'lucide-react';
import { apiRequest, errorMessage, getActiveProjectId } from '../api/client';
import { retireFirstRun } from '../api/first-run';
import { ChatMessage, LocalModel, streamCompletion, versionModels } from '../api/inference';
import { t, useLocale } from '../i18n';
import './styles/chat-page.css';
import { useFunTitle } from '../components/delight/useFun';
import { BaseTrainedComparison, BlindComparisonArena, SavedComparisonPanel } from './chat/ChatComparison';
import { ChatComposer } from './chat/ChatComposer';
import { ChatOptionsPanel } from './chat/ChatOptionsPanel';
import { ChatTranscript } from './chat/ChatTranscript';
import { ChatHelpPanel } from '../components/chat/ChatHelpPanel';
import { UNSAVED, replyLabel } from './chat/format';
import type { Answer, Comparison, Conversation } from './chat/types';

const LINKABLE_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function ChatPage({ token = '', refreshKey = 0 }: { token?: string; refreshKey?: number }) {
  const funTitle = useFunTitle();
  useLocale();
  const [models, setModels] = useState<LocalModel[]>([]);
  const [loading, setLoading] = useState(true);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const selectionDraft = useDraft('chat-selection', { conversationId: '' });
  const [conversationId, setConversationId] = selectionDraft.field('conversationId');
  const conversation = conversations.find(c => c.conversation_id === conversationId) || null;
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const draft = useDraft('chat-composer', { model: '', compare: '', comparisonMode: 'blind', compareDevice: 'cpu', prompt: '', system: '', promptFormat: 'model', device: 'cpu', temperature: 0, maxTokens: 128, seed: 42, renameTitle: '' }, conversationId || 'new');
  const [comparisonMode, setComparisonMode] = draft.field('comparisonMode');
  const baseComparison = comparisonMode === 'base-trained' || draft.status === 'empty' && conversation?.configuration.comparison_mode === 'base-trained';
  const [nextSelection, setNextSelection] = useState<{ model: string; paired: boolean } | null>(null);
  const [namedComparisons, setNamedComparisons] = useState<Comparison[]>([]);
  const [model, setModel] = draft.field('model');
  const [compare, setCompare] = draft.field('compare');
  const [compareDevice, setCompareDevice] = draft.field('compareDevice');
  const [prompt, setPrompt] = draft.field('prompt');
  const [system, setSystem] = draft.field('system');
  const [promptFormat, setPromptFormat] = draft.field('promptFormat');
  const [device, setDevice] = draft.field('device');
  const [temperature, setTemperatureValue] = draft.field('temperature');
  // Defaults may follow the selected model until the person edits a setting or restores a saved conversation.
  const temperatureChosen = useRef(draft.status !== 'empty');
  function setTemperature(value: number) { temperatureChosen.current = true; setTemperatureValue(value); }
  const [maxTokens, setMaxTokens] = draft.field('maxTokens');
  const [seed, setSeed] = draft.field('seed');
  const [renameTitle, setRenameTitle] = draft.field('renameTitle');
  const [historyOpen, setHistoryOpen] = useState(false);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [renameOpen, setRenameOpen] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const optionsId = useId(), systemId = useId(), templateId = useId();
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [answerInput, setAnswerInput] = useState<ChatMessage[]>([]);
  const [comparisons, setComparisons] = useState<Comparison[]>([]);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [voteBusy, setVoteBusy] = useState(false);
  const [busy, setBusy] = useState(false);
  // Buttons swap while generating (Regenerate ↔ Stop); if focus fell to the page, bring it back to the message box.
  const busyChanged = useRef(false);
  useEffect(() => {
    if (!busyChanged.current) { busyChanged.current = true; return; }
    if (document.activeElement === document.body) composer.current?.focus({ preventScroll: true });
  }, [busy]);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [handoffModel, setHandoffModel] = useState<{ id: string; hasTemplate: boolean; compareBase: boolean } | null>(null);
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [attaching, setAttaching] = useState(false);
  const [branches, setBranches] = useState<ChatMessage[][]>([]);
  const [branchSlot, setBranchSlot] = useState(0);
  const [editing, setEditing] = useState<{ index: number; text: string } | null>(null);
  const [exampleDraft, setExampleDraft] = useState<ExampleDraft | null>(null);
  const [failureDraft, setFailureDraft] = useState<FailureDraft | null>(null);
  // A persistent guide beside the Playground, remembered per browser and closed by default.
  const [helpOpen, setHelpOpen] = useState(() => localStorage.getItem('modelanvil_playground_help') === 'open');
  function toggleHelp() { setHelpOpen(current => { const next = !current; localStorage.setItem('modelanvil_playground_help', next ? 'open' : 'closed'); return next; }); }
  const stream = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const followOutput = useRef(true);
  useEffect(() => {
    if (stream.current && followOutput.current) stream.current.scrollTop = stream.current.scrollHeight;
  }, [messages, answers, conversationId, baseComparison]);
  const selectedModel = models.find(m => m.id === model);
  const selectedCompare = models.find(m => m.id === compare);
  const devices = selectedModel?.devices || ['cpu'];
  const comparisonDevices = selectedCompare?.devices || ['cpu'];
  const trainedModels = trainedChatModels(models);
  const pairedBase = matchedBaseModel(selectedModel, models);
  const pairReady = !!pairedBase && compare === pairedBase.id;
  const baseCompletion = isBaseCompletionModel(selectedModel);
  const provenance = modelProvenance(selectedModel, models);
  useEffect(() => {
    if (!baseComparison) return;
    setCompare(pairedBase?.id || '');
    if (pairedBase && selectedModel) {
      setMaxTokens(value => Math.min(value, sharedOutputLimit(selectedModel, pairedBase)));
    }
  }, [model, models, baseComparison]);
  useEffect(() => {
    if (!nextSelection || conversationId) return;
    setModel(nextSelection.model); setComparisonMode(nextSelection.paired ? 'base-trained' : 'blind'); setCompare('');
    const trained = models.find(value => value.id === nextSelection.model), base = matchedBaseModel(trained, models);
    setPromptFormat(trained?.chat_template && (!nextSelection.paired || base?.chat_template) ? 'model' : 'plain');
    temperatureChosen.current = false; setTemperatureValue(defaultTemperature(trained)); setNextSelection(null);
  }, [nextSelection, conversationId, models]);
  useEffect(() => { if (!selectedModel) return; if (!devices.includes(device)) setDevice(devices[0]); if (selectedModel?.max_tokens) setMaxTokens(v => Math.min(v, selectedModel.max_tokens!, Math.max(1, (selectedModel.context_limit || 2048) - 8))); }, [model, models]);
  // With exactly one chat model there is nothing to choose: select it (with its defaults) so the first message can go straight out.
  useEffect(() => { if (!loading && !model && models.length === 1) chooseModel(models[0].id); }, [loading, model, models]);
  useEffect(() => { if (!selectedCompare) return; if (!comparisonDevices.includes(compareDevice)) setCompareDevice(comparisonDevices[0]); }, [compare, models]);
  const controller = useRef<AbortController | null>(null);
  const load = useCallback(async (signal?: AbortSignal) => {
    const [catalog, history, pairs] = await Promise.all([
      apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal }),
      allResources<Conversation>('/api/v1/chat-conversations/', token, signal).then(results => ({ results })),
      allResources<Comparison>('/api/v1/chat-comparisons/', token, signal).then(results => ({ results })),
    ]);
    if (!signal?.aborted) { setModels(versionModels(catalog.data)); setConversations(history.results); setComparisons(pairs.results); }
  }, [token]);
  useEffect(() => {
    if (!token.trim()) return;
    const c = new AbortController(); setLoading(true);
    void load(c.signal).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); })
      .finally(() => { if (!c.signal.aborted) setLoading(false); });
    return () => { c.abort(); controller.current?.abort(); };
  }, [load, refreshKey, token]);
  useEffect(() => {
    if (!baseComparison || !token.trim()) return;
    const c = new AbortController();
    void allResources<Comparison>('/api/v1/chat-comparisons/?view=base-trained', token, c.signal)
      .then(values => { if (!c.signal.aborted) setNamedComparisons(values); })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [baseComparison, token, refreshKey]);
  function select(value: Conversation | null) {
    setOptionsOpen(false); setRenameOpen(false); setDeleteOpen(false);
    controller.current?.abort(); controller.current = null; setBusy(false); setConversationId(value?.conversation_id || ''); setMessages(value?.messages || []); setAnswers([]); setNotice(''); setError(''); setEditing(null);
    const saved = readBranches(value?.configuration); setBranches(saved.branches); setBranchSlot(saved.slot);
    setComparison(comparisons.find(c => c.conversation_id === value?.conversation_id) || null);
  }
  useEffect(() => {
    setMessages(conversation?.messages || []);
    const saved = readBranches(conversation?.configuration); setBranches(saved.branches); setBranchSlot(saved.slot);
    if (!conversation || draft.status !== 'empty') return;
    const config = conversation.configuration;
    setComparisonMode(config.comparison_mode === 'base-trained' ? 'base-trained' : 'blind');
    setModel(String(config.model || '')); setCompare(String(config.compare_model || '')); setDevice(String(config.device || 'cpu')); setCompareDevice(String(config.compare_device || 'cpu'));
    setSystem(String(config.system_prompt || '')); setTemperatureValue(Number(config.temperature || 0)); temperatureChosen.current = true;
    setMaxTokens(Number(config.max_tokens || 128)); setSeed(Number(config.seed ?? 42)); setPromptFormat(String(config.prompt_format || 'model'));
  }, [conversation?.conversation_id]);

  async function run(history: ChatMessage[], fork?: { messages: ChatMessage[]; branches: ChatMessage[][]; slot: number }) {
    if (controller.current || baseComparison && !pairReady) return;
    // Plain text accepts one user prompt: keep the latest message and drop system instructions a template would render.
    const inputMessages = promptMessages(history, { freshContext: baseComparison, plain: promptFormat === 'plain', system });
    const inputError = referenceInputError(selectedModel, inputMessages, maxTokens, temperature, promptFormat) || referenceInputError(selectedCompare, inputMessages, maxTokens, temperature, promptFormat);
    if (inputError) { setError(inputError); return; }
    followOutput.current = true;
    setBusy(true); setError(''); setNotice(''); setComparison(null);
    const c = new AbortController(); controller.current = c;
    const versions = fork || { messages: history, branches, slot: branchSlot };
    if (fork) { setBranches(fork.branches); setBranchSlot(fork.slot); }
    const configuration = { model, compare_model: compare || null, comparison_mode: comparisonMode, compare_device: compareDevice, device, temperature, max_tokens: maxTokens, seed, system_prompt: system, prompt_format: promptFormat,
      ...(versions.branches.length ? { branches: versions.branches, branch_slot: versions.slot } : {}) };
    setAnswerInput(inputMessages);
    const identifiers = baseComparison ? [compare, model] : [model, ...(compare ? [compare] : [])];
    announce(identifiers.length > 1 ? t('chat.generatingMany') : t('chat.generating'));
    const completed: Answer[] = [];
    setMessages(history); setAnswers(identifiers.map(id => ({ model: id, text: '', usage: null, seconds: 0, status: 'pending', role: baseComparison ? id === model ? 'trained' : 'base' : undefined })));
    let saveState = 'No completed output has been saved.';
    try {
      for (const identifier of identifiers) {
        const started = performance.now();
        const result: Answer = { model: identifier, text: '', usage: null, seconds: 0, status: 'generating', timing: newTiming(started), role: baseComparison ? identifier === model ? 'trained' : 'base' : undefined };
        if (c.signal.aborted || controller.current !== c) return;
        setAnswers(prior => prior.map(a => a.model === identifier ? { ...result } : a));
        try {
          result.requestId = await streamCompletion(token, { model: identifier, messages: inputMessages, device: identifier === model ? device : compareDevice, temperature, max_tokens: maxTokens, seed, prompt_format: promptFormat }, c.signal,
            text => { result.text += text; result.timing = recordChunk(result.timing!, performance.now()); if (controller.current === c) setAnswers(prior => prior.map(a => a.model === identifier ? { ...result } : a)); },
            usage => { result.usage = usage; });
          if (c.signal.aborted || controller.current !== c) return;
          result.seconds = (performance.now() - started) / 1000; result.status = 'completed'; completed.push({ ...result });
          // The transcript is not a live region while it streams; read the finished reply once.
          announce(`${replyLabel(result, identifiers.length)}: ${result.text || t('chat.noText')}`);
          setAnswers(prior => prior.map(a => a.model === identifier ? { ...result } : a));
        } catch (e) {
          if (c.signal.aborted) throw e;
          result.status = 'failed'; result.error = errorMessage(e); result.seconds = (performance.now() - started) / 1000;
          if (controller.current === c) setAnswers(prior => prior.map(a => a.model === identifier ? { ...result } : a));
          if (!baseComparison) throw e;
        }
      }
      if (completed.length !== identifiers.length) throw new Error('Both responses must complete before this comparison can be saved. The completed response is still available below.');
      const primary = completed.find(answer => answer.model === model)!;
      const next = [...history, { role: 'assistant' as const, content: primary.text || '[Empty completion]' }];
      setMessages(next);
      if (primary.text?.trim()) retireFirstRun(getActiveProjectId());
      const saved = await apiRequest<Conversation>(conversation ? `/api/v1/chat-conversations/${conversation.conversation_id}/` : '/api/v1/chat-conversations/', token,
        { method: conversation ? 'PATCH' : 'POST', signal: c.signal, body: JSON.stringify({ title: questionText(history.find(m => m.role === 'user')?.content || '').slice(0, 180) || 'Conversation',
          messages: next, configuration, ...(conversation ? { revision_no: conversation.revision_no } : {}) }) });
      if (c.signal.aborted || controller.current !== c) return;
      saveState = 'Conversation saved. Comparison save has not been confirmed.';
      setConversations(prior => [saved, ...prior.filter(v => v.conversation_id !== saved.conversation_id)]);
      setPrompt(''); setConversationId(saved.conversation_id);
      if (completed.length === 2) {
        const pair = await apiRequest<Comparison>(`/api/v1/chat-comparisons/${baseComparison ? '?view=base-trained' : ''}`, token, { method: 'POST', signal: c.signal,
          body: JSON.stringify({ conversation_id: saved.conversation_id, messages: inputMessages,
            responses: completed.map(answer => ({ request_id: answer.requestId, text: answer.text })) }) });
        if (c.signal.aborted || controller.current !== c) return;
        saveState = 'Conversation and informal comparison saved.'; setComparison(pair);
        if (baseComparison) setNamedComparisons(prior => [pair, ...prior.filter(value => value.comparison_id !== pair.comparison_id)]);
      }
      await load(c.signal);
      if (controller.current === c) setNotice(baseComparison ? 'Base and trained responses saved with the same prompt and generation settings.' : completed.length === 2 ? 'Conversation and comparison saved. Choose your preferred response to reveal the model names.' : 'Conversation saved.');
    } catch (e) {
      if (controller.current !== c) return;
      if (c.signal.aborted) setNotice(`Generation stopped. Partial output was not saved. ${saveState}`);
      else { setError(errorMessage(e)); setNotice(saveState); }
      setAnswers(prior => prior.map(a => a.status !== 'completed' ? { ...a, status: c.signal.aborted ? 'stopped' : 'failed' } : a));
    } finally { if (controller.current === c) { controller.current = null; setBusy(false); } }
  }
  function send(event: React.FormEvent) {
    event.preventDefault(); const question = prompt.trim(); if (!question || busy || voteBusy || attaching || !model || baseComparison && !pairReady) return;
    const text = composeMessage(question, fittedAttachments);
    if (attachments.length) setAttachments([]);
    void run(messages.at(-1)?.role === 'user' && messages.at(-1)?.content === text ? messages : [...messages, { role: 'user', content: text }]);
  }
  function regenerate() {
    const history = messages.at(-1)?.role === 'assistant' ? messages.slice(0, -1) : messages;
    if (history.at(-1)?.role !== 'user') return;
    void run(history, messages.at(-1)?.role === 'assistant' && !baseComparison ? addVersion({ messages, branches, slot: branchSlot }, history) : undefined);
  }
  function submitEdit(event: React.FormEvent) {
    event.preventDefault(); if (!editing || locked || !model) return;
    const text = editing.text.trim(); const original = messages[editing.index];
    if (!text || !original) return;
    setEditing(null);
    if (text === original.content) return;
    const history = [...messages.slice(0, editing.index), { role: 'user' as const, content: text }];
    void run(history, addVersion({ messages, branches, slot: branchSlot }, history));
  }
  async function switchVersion(target: number) {
    if (locked || !conversation) return;
    const next = chooseVersion({ messages, branches, slot: branchSlot }, target);
    setMessages(next.messages); setBranches(next.branches); setBranchSlot(next.slot); setAnswers([]); setComparison(null); setEditing(null);
    try {
      const saved = await apiRequest<Conversation>(`/api/v1/chat-conversations/${conversation.conversation_id}/`, token, { method: 'PATCH',
        body: JSON.stringify({ messages: next.messages, revision_no: conversation.revision_no, configuration: { ...conversation.configuration, branches: next.branches, branch_slot: next.slot } }) });
      setConversations(prior => prior.map(c => c.conversation_id === saved.conversation_id ? saved : c));
    } catch (e) { setError(errorMessage(e)); }
  }
  async function attachFiles(files: FileList | File[] | null) {
    const list = Array.from(files || []).slice(0, 4);
    if (!list.length || busy || attaching) return;
    setAttaching(true); setError('');
    try {
      const added: ChatAttachment[] = [];
      for (const file of list) {
        if (file.size > 1024 * 1024) throw new Error(`${file.name} is larger than 1 MiB. Attach a smaller file.`);
        added.push(await extractDocument(token, file));
      }
      setAttachments(prior => [...prior, ...added]);
      setNotice(added.length === 1 ? `${added[0].name} is attached. Ask a question about it.` : `${added.length} documents are attached. Ask a question about them.`);
    } catch (e) { setError(errorMessage(e)); }
    finally { setAttaching(false); }
  }
  function saveExample(index: number, reply: string) {
    const prior = messages.slice(0, index).filter(m => m.role !== 'system');
    setExampleDraft({ history: system.trim() ? [{ role: 'system', content: system }, ...prior] : prior, reply, conversationId: conversation?.conversation_id, modelName: selectedModel?.name });
  }
  function reportBad(index: number, reply: string) {
    const prior = messages.slice(0, index).filter(m => m.role !== 'system');
    setFailureDraft({ history: system.trim() ? [{ role: 'system', content: system }, ...prior] : prior, reply, modelId: selectedModel?.id });
  }
  function exportConversation() {
    const blob = new Blob([JSON.stringify({ conversation, messages, answers, comparisons: comparisons.filter(c => c.conversation_id === conversation?.conversation_id) }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob); const anchor = document.createElement('a');
    anchor.href = url; anchor.download = 'modelanvil-conversation.json'; anchor.click(); URL.revokeObjectURL(url);
  }
  function exportMarkdown() {
    const blob = new Blob([conversationMarkdown(conversation, messages)], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob); const anchor = document.createElement('a');
    anchor.href = url; anchor.download = 'modelanvil-conversation.md'; anchor.click(); URL.revokeObjectURL(url);
  }
  async function recordVote(vote: string) {
    if (!comparison) return;
    setVoteBusy(true); setError('');
    try {
      const saved = await apiRequest<Comparison>(`/api/v1/chat-comparisons/${comparison.comparison_id}/vote/`, token,
        { method: 'POST', body: JSON.stringify({ vote }) });
      setComparison(saved); setComparisons(prior => prior.map(c => c.comparison_id === saved.comparison_id ? saved : c));
      setNotice('Preference saved with the exact generated responses.');
    } catch (e) { setError(errorMessage(e)); }
    finally { setVoteBusy(false); }
  }
  async function renameConversation(event: React.FormEvent) {
    event.preventDefault(); if (!conversation || !renameTitle.trim()) return;
    setBusy(true); setError('');
    try {
      const saved = await apiRequest<Conversation>(`/api/v1/chat-conversations/${conversation.conversation_id}/`, token, { method: 'PATCH', body: JSON.stringify({ title: renameTitle.trim(), revision_no: conversation.revision_no }) });
      setConversations(prior => prior.map(c => c.conversation_id === saved.conversation_id ? saved : c)); setRenameTitle(''); setRenameOpen(false); setNotice('Conversation renamed.');
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function deleteConversation() {
    if (!conversation) return;
    setBusy(true); setError('');
    try { await apiRequest(`/api/v1/chat-conversations/${conversation.conversation_id}/`, token, { method: 'DELETE' }); draft.discard(); select(null); await load(); setNotice('Conversation deleted.'); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function sendToReview() {
    if (!comparison) return;
    setVoteBusy(true); setError('');
    try { const result = await apiRequest<{ campaign_id: string }>(`/api/v1/chat-comparisons/${comparison.comparison_id}/review-batch/`, token, { method: 'POST', body: '{}' }); window.location.hash = `#annotation?campaign=${result.campaign_id}`; }
    catch (e) { setError(errorMessage(e)); } finally { setVoteBusy(false); }
  }
  const handoffError = useResourceHandoff(token, (kind, value) => { if (kind === 'model-version') {
    select(null); setHandoffModel({ id: value.model_version_id || '', hasTemplate: !!value.chat_template, compareBase: new URLSearchParams(window.location.hash.split('?')[1]).get('compare_base') === '1' });
  } });
  useEffect(() => {
    if (!handoffModel || conversationId || !models.length) return;
    const base = matchedBaseModel(models.find(value => value.id === handoffModel.id), models);
    setModel(handoffModel.id); setCompare(handoffModel.compareBase ? base?.id || '' : ''); setComparisonMode(handoffModel.compareBase ? 'base-trained' : 'blind'); setSystem('');
    setPromptFormat(handoffModel.hasTemplate && (!handoffModel.compareBase || base?.chat_template) ? 'model' : 'plain');
    temperatureChosen.current = false; setTemperatureValue(defaultTemperature(models.find(value => value.id === handoffModel.id)));
    setNotice(handoffModel.compareBase ? 'Your trained model and its recorded base are selected. Test the same prompt on both.' : 'Your model is selected and ready. Ask a question from your dataset, then try a new example.');
    // Consume the handoff so reloading restores the saved conversation instead of starting over.
    const query = new URLSearchParams(window.location.hash.split('?')[1]);
    query.delete('model_version'); query.delete('compare_base');
    window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}#chat${query.size ? `?${query}` : ''}`);
    setHandoffModel(null);
  }, [handoffModel, conversationId, models]);
  function changeView(paired: boolean) {
    const candidate = paired ? trainedModels.find(value => value.id === model) || trainedModels.find(value => matchedBaseModel(value, models)) || trainedModels[0] : selectedModel;
    select(null); setHandoffModel(null); setNextSelection({ model: candidate?.id || '', paired });
  }
  function chooseModel(id: string) {
    setHandoffModel(null); setModel(id);
    const candidate = models.find(m => m.id === id);
    const defaults = modelDefaults(candidate);
    setPromptFormat(candidate?.format === 'external' || candidate?.chat_template && (!baseComparison || matchedBaseModel(candidate, models)?.chat_template) ? defaults.promptFormat : 'plain');
    if (candidate?.format === 'cpu-reference' || candidate?.format === 'vision') { temperatureChosen.current = false; setTemperatureValue(0); }
    else if (!temperatureChosen.current) setTemperatureValue(defaultTemperature(candidate));
    if (id === compare) setCompare('');
    setDevice(defaults.device);
  }
  function changeCompare(value: string) {
    setCompare(value);
    setCompareDevice(modelDefaults(models.find(m => m.id === value)).device);
  }
  const savedNamed = comparison?.sides.some(side => side.role) ? comparison : namedComparisons.filter(pair => pair.conversation_id === conversationId).sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at))[0];
  const namedAnswers: Answer[] = answers.length ? answers : (savedNamed?.sides || []).filter(side => side.role && side.model).sort((a, b) => a.role === b.role ? 0 : a.role === 'base' ? -1 : 1).map(side => ({ model: side.model!, name: side.name, role: side.role, text: side.text, usage: side.usage || null, seconds: side.elapsed_seconds || 0, status: 'completed' }));
  const comparisonAnswers: Answer[] = namedAnswers.length ? namedAnswers : [
    { model: pairedBase?.id || 'base', name: pairedBase?.name || (loading ? 'Loading base model…' : 'Base model unavailable'), role: 'base', text: '', usage: null, seconds: 0, status: 'idle' },
    { model: selectedModel?.id || 'trained', name: selectedModel?.name || (loading ? 'Loading trained model…' : 'Choose a trained model'), role: 'trained', text: '', usage: null, seconds: 0, status: 'idle' },
  ];
  const draftUnsaved = UNSAVED.includes(draft.status);
  const showOptions = optionsOpen || !!error || !!handoffError || baseComparison && !loading && !pairReady || draftUnsaved;
  const singleAnswer = !comparison && answers.length === 1 ? answers[0] : null;
  const comparisonInputMessages = answers.length ? answerInput : savedNamed?.messages || [];
  const view: 'chat' | 'compare' = baseComparison ? 'compare' : 'chat';
  const [workspace, setWorkspace] = useState<'conversation' | 'tools' | 'research'>('conversation');
  const locked = busy || voteBusy;
  const usedCharacters = messages.reduce((total, message) => total + message.content.length, 0) + system.length + prompt.trim().length + 2;
  const replyReserve = Math.min(4000, maxTokens * 8);
  const fittedAttachments = fitAttachments(attachments, CONVERSATION_CHARACTER_LIMIT - usedCharacters - replyReserve);
  const attachedCharacters = fittedAttachments.reduce((total, attachment) => total + attachment.text.length, 0);
  const contextWarning = attachments.length && selectedModel?.context_limit && estimateTokens(attachedCharacters + prompt.length) > selectedModel.context_limit
    ? `About ${formatCount(estimateTokens(attachedCharacters + prompt.length))} tokens, but ${modelDisplayName(selectedModel.name)} reads ${formatCount(selectedModel.context_limit)}. Generation may refuse it or cut it off.` : '';
  const maxOutputTokens = baseComparison ? sharedOutputLimit(selectedModel, pairedBase) : selectedModel?.max_tokens || 256;
  const settings = { compare, device, compareDevice, promptFormat, maxTokens, temperature, seed, system };

  return <div className={`chat-page${baseComparison ? ' chat-page-comparison' : ''}`} data-options-open={showOptions}>
    <div className="chat-toolbar">
      <SegmentedControl className="chat-view-switch" label={t('chat.view')} value={workspace === 'conversation' ? view : workspace} onChange={next => { if (next === 'tools' || next === 'research') setWorkspace(next); else { setWorkspace('conversation'); changeView(next === 'compare'); } }}
        options={[{ value: 'chat', label: t('chat.viewChat'), disabled: locked }, { value: 'compare', label: t('chat.viewCompare'), disabled: locked }, { value: 'tools', label: t('chat.viewTools'), disabled: locked }, { value: 'research', label: t('chat.viewResearch'), disabled: locked }]} />
      <Select className="chat-model-select" aria-label={baseComparison ? t('chat.trainedModel') : t('chat.model')} value={model} required disabled={busy} onChange={event => chooseModel(event.target.value)}>
        <option value="">{baseComparison ? t('chat.selectTrained') : t('chat.selectModel')}</option>
        {(baseComparison ? trainedModels : models).map(m => <option key={m.id} value={m.id}>{modelDisplayName(m.name)}{isBaseCompletionModel(m) ? ' · base completion' : ''}</option>)}
      </Select>
      {!baseComparison && <ChatPresets token={token} refreshKey={refreshKey} disabled={locked}
        current={{ system_prompt: system, temperature, max_tokens: maxTokens, seed, prompt_format: promptFormat }}
        onApply={preset => { const fitted = fitPreset(preset, selectedModel); setSystem(fitted.system_prompt); setTemperature(fitted.temperature); setMaxTokens(fitted.max_tokens); setSeed(fitted.seed); setPromptFormat(fitted.prompt_format); }}
        onError={setError} onNotice={setNotice} />}
      {baseComparison && <Field className="chat-base-field" aria-label={t('chat.baseModel')} readOnly value={pairedBase ? modelDisplayName(pairedBase.name) : loading ? 'Loading base model…' : 'Base model unavailable for chat'} />}
      <div className="chat-toolbar-actions">
        <Button className="chat-help-toggle" type="button" variant="quiet" icon aria-label="Playground help" title="Playground help" aria-expanded={helpOpen} aria-controls={helpOpen ? 'chat-help' : undefined} onClick={toggleHelp}><CircleHelp size={17} aria-hidden="true" /></Button>
        <Button type="button" disabled={locked} onClick={() => select(null)}><Plus size={16} aria-hidden="true" />{t('chat.newConversation')}</Button>
        <Menu label={t('chat.actions')} icon={<MoreHorizontal size={18} aria-hidden="true" />}>
          <MenuSection>
            <Button type="button" variant="quiet" disabled={busy || !messages.length} onClick={exportConversation}><Download size={16} aria-hidden="true" />{t('chat.export')}</Button>
            <Button type="button" variant="quiet" icon disabled={busy || !messages.length} onClick={exportMarkdown} aria-label="Export Markdown" title="Export Markdown"><FileText size={16} aria-hidden="true" /></Button>
            <Button type="button" variant="quiet" disabled={!conversation || locked} onClick={() => { setRenameTitle(conversation?.title || ''); setRenameOpen(true); }}><Pencil size={16} aria-hidden="true" />{t('chat.rename')}</Button>
            <Button type="button" variant="quiet" disabled={!conversation || locked} onClick={() => setDeleteOpen(true)}><Trash2 size={16} aria-hidden="true" />{t('chat.delete')}</Button>
          </MenuSection>
        </Menu>
        {baseComparison && <Button className="chat-mobile-options" type="button" variant="quiet" icon aria-label={t('chat.options')} title={t('chat.options')} aria-expanded={showOptions} aria-controls={optionsId} onClick={() => setOptionsOpen(value => !value)}><SlidersHorizontal size={17} aria-hidden="true" /></Button>}
      </div>
    </div>
    {selectedModel && (baseCompletion || provenance.fineTuned) && <div className="chat-model-lineage">
      {baseCompletion && <><span className="chat-model-kind">Base completion model</span><span>No chat template: it continues text instead of following instructions. Plain text is selected.</span></>}
      {provenance.fineTuned && <span className="chat-model-origin">
        {provenance.baseModelId ? <>Trained from {LINKABLE_ID.test(provenance.baseModelId) ? <a href={resourceHash('model-version', provenance.baseModelId)}>{provenance.baseModel ? modelDisplayName(provenance.baseModel.name) : provenance.baseModelId.slice(0, 8)}</a> : provenance.baseModel ? modelDisplayName(provenance.baseModel.name) : provenance.baseModelId.slice(0, 8)}</> : 'Base model not recorded'}
        {provenance.trainingRunId && <> · {LINKABLE_ID.test(provenance.trainingRunId) ? <a href={`#runs/training/${provenance.trainingRunId}`}>Open training run</a> : `run ${provenance.trainingRunId.slice(0, 8)}`}</>}
      </span>}
    </div>}
    {workspace === 'tools' ? <ToolsChat key={`tools-${token}`} token={token} refreshKey={refreshKey} /> : workspace === 'research' ? <ResearchChat key={`research-${token}`} token={token} refreshKey={refreshKey} /> : <>
    <ChatOptionsPanel id={optionsId} systemId={systemId} templateId={templateId} conversations={conversations} conversation={conversation} historyOpen={historyOpen}
      onToggleHistory={setHistoryOpen} onSelectConversation={id => { select(conversations.find(c => c.conversation_id === id) || null); setHistoryOpen(false); }}
      locked={locked} busy={busy} baseComparison={baseComparison} model={model} models={models} selectedModel={selectedModel}
      devices={devices} comparisonDevices={comparisonDevices} settings={settings} maxOutputTokens={maxOutputTokens}
      onChange={{ compare: changeCompare, device: setDevice, compareDevice: setCompareDevice, promptFormat: setPromptFormat, maxTokens: setMaxTokens, temperature: setTemperature, seed: setSeed, system: setSystem }} token={token} />
    {handoffError && <p className="error-text" role="alert">{handoffError}</p>}
    {error && <p className="error-text" role="alert">{error}</p>}
    {notice && <p className={namedAnswers.length ? 'chat-notice chat-notice-saved' : 'chat-notice'} role="status">{notice}</p>}
    {loading && <p className="muted" role="status">{t('chat.loading')}</p>}
    {baseComparison && !loading && !pairReady && <p className="muted" role="status">{pairedBase ? 'Preparing the base model comparison…' : trainedModels.length ? 'The exact base model is unavailable. Choose another trained model or restore its base in Models.' : 'No completed trained models are available for comparison. Complete a training run first.'}</p>}
    {!loading && models.length > 0 && !baseComparison && <ContextTip id="playground-compare">After a fine-tune, open <strong>Base vs trained</strong> to see side by side what your examples changed.</ContextTip>}
    {!loading && !models.length && <EmptyState title={funTitle('No chat models yet', 'fun.empty.chatModels')} description="Set up the model recommended for this computer in about a minute, or add one from Hugging Face or your own files."
      action={<><LinkButton variant="primary" size="sm" href="#get-started">Set up a model</LinkButton><LinkButton variant="quiet" size="sm" href="#models">Browse models</LinkButton></>} />}
    {helpOpen && <ChatHelpPanel id="chat-help" model={selectedModel}
      onOpenSkill={skill => { setHelpOpen(false); if (skill.id === 'tools') setWorkspace('tools'); else if (skill.id === 'documents') setWorkspace('research'); else { setWorkspace('conversation'); changeView(skill.id === 'compare'); } }}
      onClose={() => { setHelpOpen(false); localStorage.setItem('modelanvil_playground_help', 'closed'); }} />}
    <div className="chat-stream" ref={stream} onScroll={event => { const area = event.currentTarget; followOutput.current = area.scrollHeight - area.scrollTop - area.clientHeight < 80; }}>
      {!baseComparison && <ChatTranscript messages={messages} answers={answers} branches={branches} branchSlot={branchSlot} editing={editing} locked={locked} busy={busy}
        conversationReady={!!conversation} ratingScope={conversation?.conversation_id || 'new'} token={token} modelReady={!!model} loading={loading} hasModels={models.length > 0} selectedModelName={selectedModel?.name} baseCompletion={baseCompletion} singleAnswer={singleAnswer}
        suggestions={promptSuggestions(selectedModel)} onUseSuggestion={text => { setPrompt(text); composer.current?.focus({ preventScroll: true }); }}
        onSwitchVersion={switchVersion} onSaveExample={saveExample} onReport={reportBad}
        onStartEdit={(index, text) => setEditing({ index, text })} onChangeEdit={(index, text) => setEditing({ index, text })}
        onCancelEdit={() => setEditing(null)} onSubmitEdit={submitEdit} />}
      {baseComparison && <BaseTrainedComparison comparisonInputMessages={comparisonInputMessages} savedNamed={savedNamed} namedComparisons={namedComparisons}
        conversationId={conversationId} comparisonAnswers={comparisonAnswers} models={models} busy={busy} hasAnswers={answers.length > 0}
        onSelectSaved={id => setComparison(namedComparisons.find(pair => pair.comparison_id === id) || null)} />}
      {comparison && !baseComparison && <SavedComparisonPanel comparison={comparison} comparisons={comparisons} conversationId={conversation?.conversation_id || ''} locked={locked}
        onSelect={id => setComparison(comparisons.find(c => c.comparison_id === id) || null)}
        onSendToReview={() => void sendToReview()} onVote={vote => void recordVote(vote)} />}
      {!comparison && !baseComparison && answers.length > 1 && <BlindComparisonArena answers={answers} />}
    </div>
    <ChatComposer prompt={prompt} onPromptChange={setPrompt} busy={busy} locked={locked} voteBusy={voteBusy} attaching={attaching}
      attachments={attachments} fitted={fittedAttachments} contextWarning={contextWarning} baseComparison={baseComparison} baseCompletion={baseCompletion} pairReady={pairReady}
      modelReady={!!model} canRegenerate={messages.length > 0} composerRef={composer} onAttach={attachFiles}
      modelSummary={composerModelSummary(selectedModel, device)}
      temperature={temperature} onTemperatureChange={setTemperature}
      maxTokens={maxTokens} maxOutputTokens={maxOutputTokens} onMaxTokensChange={value => setMaxTokens(value)}
      seed={seed} onSeedChange={value => setSeed(value)} onOpenTools={() => setWorkspace('tools')}
      promptFormat={promptFormat} onPromptFormatChange={value => setPromptFormat(value)}
      onRemoveAttachment={index => setAttachments(prior => prior.filter((_, i) => i !== index))}
      onSubmit={send} onStop={() => controller.current?.abort()} onRegenerate={regenerate} />
    {draftUnsaved && <DraftIndicator draft={draft} disabled={locked} />}
    </>}
    <ReportFailureDialog token={token} draft={failureDraft} onClose={() => setFailureDraft(null)}
      onSent={() => { setFailureDraft(null); setNotice(t('chat.report.sent')); }} />
    <SaveExampleDialog token={token} draft={exampleDraft} onClose={() => setExampleDraft(null)}
      onSaved={count => { setExampleDraft(null); setNotice(`Saved as a training example. ${count} saved in this project; use them from Fine-tune.`); }} />
    <ConversationDialogs title={conversation?.title} busy={busy} renameOpen={renameOpen} renameTitle={renameTitle} deleteOpen={deleteOpen}
      onRenameTitle={setRenameTitle} onRename={renameConversation} onCloseRename={() => setRenameOpen(false)} onDelete={() => { setDeleteOpen(false); void deleteConversation(); }} onCloseDelete={() => setDeleteOpen(false)} />
  </div>;
}
