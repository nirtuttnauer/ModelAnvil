import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { ArrowRight, ArrowUp, Check, Copy, Cpu, Flame, LoaderCircle, MessageSquare, Package, Sparkles, Timer, X } from 'lucide-react';
import { Badge, Button, MultilineField, Notice, Select } from '../components/ui';
import { apiRequest, errorMessage, getActiveProjectId } from '../api/client';
import { streamCompletion, type LocalModel, type TokenUsage } from '../api/inference';
import type { GuidedOptions } from '../api/guided-training';
import { Embers, useCelebrateOnce } from '../components/delight/Celebration';
import { STARTER_PROMPTS, chatModels, currentStep, deviceLabel, firstRunKey, firstRunProgress, formatClock, formatDuration, markFirstRun, memoryLabel, parameterLabel, preferredDevice, readFirstRun, stepIndex, type FirstRunRecord, type FirstRunStep } from '../api/first-run';
import { DesktopRuntimeSetup } from '../components/training/DesktopRuntimeSetup';
import { t, tp } from '../i18n';
import './styles/get-started.css';

const START_COMMAND = 'python manage.py run_local';

function useFirstRun(project: string | null) {
  const key = firstRunKey(project);
  const [record, setRecord] = useState<FirstRunRecord>(() => readFirstRun(localStorage.getItem(key), Date.now()));
  useEffect(() => { setRecord(readFirstRun(localStorage.getItem(key), Date.now())); }, [key]);
  useEffect(() => { try { localStorage.setItem(key, JSON.stringify(record)); } catch { /* storage full or blocked */ } }, [key, record]);
  const mark = useCallback((milestone: 'computerAt' | 'modelAt' | 'replyAt' | 'fineTuneAt') => setRecord(r => markFirstRun(r, milestone, Date.now())), []);
  const dismiss = useCallback((dismissed: boolean) => setRecord(r => ({ ...r, dismissed: dismissed || undefined })), []);
  return { record, mark, dismiss };
}


function Step({ step, open, done, icon, title, summary, children }: { step: FirstRunStep; open: boolean; done: boolean; icon: ReactNode; title: string; summary?: ReactNode; children?: ReactNode }) {
  return <li className="first-run-step" data-state={done ? 'done' : open ? 'open' : 'waiting'} aria-current={open ? 'step' : undefined} id={`first-run-${step}`}>
    <span className="first-run-marker" aria-hidden="true">{done ? <Check size={16} strokeWidth={2.5} /> : icon}</span>
    <div className="first-run-body">
      <h2>{title}{done && <span className="sr-only">{t('start.done')}</span>}</h2>
      {summary && <div className="first-run-summary">{summary}</div>}
      {open && children && <div className="first-run-content">{children}</div>}
    </div>
  </li>;
}

function CopyCommand({ command }: { command: string }) {
  const [copied, setCopied] = useState(false);
  return <div className="first-run-command">
    <code>{command}</code>
    <Button type="button" variant="quiet" size="sm" onClick={() => { void navigator.clipboard?.writeText(command).then(() => { setCopied(true); setTimeout(() => setCopied(false), 2000); }); }}>
      {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}{copied ? t('start.copied') : t('start.copy')}
    </Button>
  </div>;
}

interface Reply { text: string; status: 'idle' | 'waiting' | 'streaming' | 'done' | 'failed'; firstTokenMs?: number; totalMs?: number; usage?: TokenUsage; error?: string }

/** The guided first run: detect the computer, get a model, see a first reply, then optionally fine-tune. */
export function GetStartedPage({ token, refreshKey = 0, onNavigate }: { token: string; refreshKey?: number; onNavigate: (page: string) => void }) {
  const project = getActiveProjectId();
  const { record, mark, dismiss } = useFirstRun(project);
  const [options, setOptions] = useState<GuidedOptions | null>(null);
  const [optionsError, setOptionsError] = useState('');
  const [models, setModels] = useState<LocalModel[] | null>(null);
  const [modelsError, setModelsError] = useState('');
  const [setupBusy, setSetupBusy] = useState(false);
  const [setupError, setSetupError] = useState('');
  const [selected, setSelected] = useState('');
  const [prompt, setPrompt] = useState('');
  const [asked, setAsked] = useState('');
  const [reply, setReply] = useState<Reply>({ text: '', status: 'idle' });
  const [now, setNow] = useState(Date.now());
  const chat = useRef<AbortController | null>(null);

  const loadModels = useCallback(async (signal?: AbortSignal) => {
    try { const result = await apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal }); setModels(chatModels(result.data)); setModelsError(''); return chatModels(result.data); }
    catch (e) { if (!signal?.aborted) setModelsError(errorMessage(e)); return null; }
  }, [token]);

  const ready = Boolean(options?.compute.available);
  const available = models ?? [];
  const hasModel = available.length > 0;
  const replied = Boolean(record.replyAt);
  const step = currentStep({ computerReady: ready, hasModel, replied });
  const finished = Boolean(record.replyAt);
  // Embers once per device when the journey completes; decoration only.
  const celebrating = useCelebrateOnce(`first-run:${project ?? 'local'}`, finished);

  // Poll the computer while it is offline, and its model list until one is chat-ready.
  useEffect(() => {
    const controller = new AbortController();
    const poll = async () => {
      try { const value = await apiRequest<GuidedOptions>('/api/v1/fine-tuning/options/', token, { signal: controller.signal }); setOptions(value); setOptionsError(''); }
      catch (e) { if (!controller.signal.aborted) setOptionsError(errorMessage(e)); }
      if (!controller.signal.aborted) await loadModels(controller.signal);
    };
    void poll();
    const timer = setInterval(() => { if (document.visibilityState === 'visible' && (!ready || !hasModel)) void poll(); }, 3000);
    return () => { controller.abort(); clearInterval(timer); };
  }, [token, refreshKey, ready, hasModel, loadModels]);

  useEffect(() => { if (ready) mark('computerAt'); }, [ready, mark]);
  useEffect(() => { if (hasModel) mark('modelAt'); }, [hasModel, mark]);
  useEffect(() => { if (hasModel && !available.some(m => m.id === selected)) setSelected(available[0].id); }, [models]);
  useEffect(() => { if (finished) return; const timer = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(timer); }, [finished]);
  useEffect(() => () => chat.current?.abort(), []);

  async function setUpModel() {
    if (!options) return;
    setSetupBusy(true); setSetupError('');
    try {
      await apiRequest('/api/v1/fine-tuning/setup/', token, { method: 'POST', body: JSON.stringify({ model: options.model.id }) });
      const list = await loadModels();
      if (list && !list.length) setSetupError(t('start.notReady'));
    } catch (e) { setSetupError(errorMessage(e)); }
    finally { setSetupBusy(false); }
  }

  async function send(event?: FormEvent, text = prompt) {
    event?.preventDefault();
    const model = available.find(m => m.id === selected);
    if (!model || !text.trim() || reply.status === 'waiting' || reply.status === 'streaming') return;
    chat.current?.abort();
    const controller = new AbortController(); chat.current = controller;
    const started = performance.now();
    setAsked(text.trim()); setPrompt('');
    setReply({ text: '', status: 'waiting' });
    let first: number | undefined, output = '';
    try {
      await streamCompletion(token, { model: model.id, messages: [{ role: 'user', content: text.trim() }], device: preferredDevice(model), temperature: 0.7,
        max_tokens: Math.min(160, model.max_tokens || 160), seed: 42, prompt_format: 'model' }, controller.signal,
      chunk => { first ??= performance.now() - started; output += chunk; setReply(r => ({ ...r, text: output, status: 'streaming', firstTokenMs: first })); },
      usage => setReply(r => ({ ...r, usage })));
      if (controller.signal.aborted) return;
      setReply(r => ({ ...r, status: 'done', totalMs: performance.now() - started }));
      if (output.trim()) mark('replyAt');
    } catch (e) {
      if (!controller.signal.aborted) setReply(r => ({ ...r, status: 'failed', error: errorMessage(e) }));
    }
  }

  const elapsed = (record.replyAt ?? now) - record.startedAt;
  const loading = options === null && models === null && !optionsError;
  const progress = firstRunProgress({ computerReady: ready, hasModel, replied, tuned: Boolean(record.fineTuneAt) });
  const open = (s: FirstRunStep) => !loading && s === step;
  const done = (s: FirstRunStep) => stepIndex(s) < stepIndex(step) || (s === 'tune' && Boolean(record.fineTuneAt));
  const selectedModel = available.find(m => m.id === selected);

  return <div className="first-run">
    {celebrating && <Embers />}
    <header className="first-run-hero">
      <div>
        <p className="first-run-eyebrow"><Sparkles size={14} aria-hidden="true" /> {t('start.eyebrow')}</p>
        <h1>{finished ? t('start.titleDone') : t('start.title')}</h1>
        <p>{finished ? t('start.leadDone', { duration: formatDuration(elapsed) }) : t('start.lead')}</p>
        <div className="first-run-progress">
          <progress value={progress.completed} max={progress.total} aria-label={t('start.steps')} />
          <span aria-hidden="true">{progress.completed}/{progress.total}</span>
        </div>
      </div>
      <div className="first-run-clock" data-finished={finished || undefined} aria-live="off">
        <Timer size={16} aria-hidden="true" />
        <span><small>{finished ? t('start.firstReplyAfter') : t('start.setupTime')}</small><strong>{finished ? formatDuration(elapsed) : formatClock(elapsed)}</strong></span>
      </div>
    </header>

    {loading && <p className="first-run-loading"><LoaderCircle size={16} className="feedback-spinner" aria-hidden="true" /> {t('start.checking')}</p>}

    <ol className="first-run-steps" aria-label={t('start.steps')}>
      <Step step="computer" open={open('computer')} done={done('computer') || ready} icon={<Cpu size={16} />} title={t('start.computer')}
        summary={ready ? <span className="first-run-facts">
          <Badge tone="success">{t('start.ready')}</Badge>
          <span><small>{t('start.accelerator')}</small>{deviceLabel(options?.compute.device)}</span>
          <span><small>{t('start.memory')}</small>{memoryLabel(options?.compute.memory_bytes)}</span>
          {record.computerAt && <span><small>{t('start.detectedAfter')}</small>{formatDuration(record.computerAt - record.startedAt)}</span>}
        </span> : !open('computer') && hasModel ? <span className="muted">{t('start.offlineHasModel')}</span> : undefined}>
        {options?.compute.desktop_runtime ? <>
          {/* The desktop app runs the service itself; it may only need the training runtime. */}
          <p>{options.compute.message}</p>
          <DesktopRuntimeSetup token={token} runtime={options.compute.desktop_runtime} />
          {options.compute.desktop_runtime.state === 'installed' && <p className="first-run-waiting" role="status"><LoaderCircle size={14} className="feedback-spinner" aria-hidden="true" /> {t('start.waitingDesktop')}</p>}
        </> : <>
          <p>{t('start.runService')}</p>
          <CopyCommand command={START_COMMAND} />
          <p className="first-run-waiting" role="status"><LoaderCircle size={14} className="feedback-spinner" aria-hidden="true" /> {t('start.waitingService')}</p>
          {options && !options.compute.available && options.compute.message && !options.compute.message.includes('run_local') && <Notice tone="caution" as="p">{options.compute.message}</Notice>}
        </>}
        {optionsError && <Notice tone="error" role="alert">{optionsError}</Notice>}
      </Step>

      <Step step="model" open={open('model')} done={done('model') || hasModel} icon={<Package size={16} />} title={t('start.model')}
        summary={hasModel ? <span className="first-run-facts">
          <Badge tone="success">{t('start.ready')}</Badge>
          <span><small>{t('start.modelLabel')}</small>{available.length === 1 ? available[0].name : tp('start.modelCount', available.length)}</span>
          {record.modelAt && <span><small>{t('start.readyAfter')}</small>{formatDuration(record.modelAt - record.startedAt)}</span>}
        </span> : undefined}>
        {options && <div className="first-run-model">
          <div className="first-run-model-head"><strong>{options.model.name}</strong><Badge tone="info">{t('start.recommended')}</Badge></div>
          <p>{options.model.description}</p>
          <p className="muted">{t('start.modelFacts', { params: parameterLabel(options.model.parameters), license: options.model.license, device: deviceLabel(options.compute.device), memory: memoryLabel(options.compute.memory_bytes) })}</p>
          <div className="first-run-actions">
            <Button type="button" variant="primary" size="lg" disabled={setupBusy || !ready} onClick={() => void setUpModel()}>
              {setupBusy ? <><LoaderCircle size={16} className="feedback-spinner" aria-hidden="true" /> {t('start.settingUp')}</> : <>{t('start.setUp')} <ArrowRight size={16} aria-hidden="true" /></>}
            </Button>
            <Button type="button" variant="quiet" onClick={() => onNavigate('Models')}>{t('start.otherModel')}</Button>
          </div>
        </div>}
        {setupError && <Notice tone="error" role="alert">{setupError}</Notice>}
        {modelsError && <Notice tone="error" role="alert">{modelsError}</Notice>}
      </Step>

      <Step step="chat" open={!loading && hasModel && (step === 'chat' || step === 'tune')} done={done('chat') || replied} icon={<MessageSquare size={16} />} title={t('start.chat')}
        summary={replied ? <span className="first-run-facts">
          <Badge tone="success">{t('start.doneBadge')}</Badge>
          <span><small>{t('start.firstReplyAfter')}</small>{formatDuration((record.replyAt ?? 0) - record.startedAt)}</span>
          {reply.firstTokenMs !== undefined && <span><small>{t('start.firstWordIn')}</small>{t('start.seconds', { n: (reply.firstTokenMs / 1000).toFixed(1) })}</span>}
        </span> : undefined}>
        {(asked || reply.status !== 'idle') && <div className="first-run-transcript" aria-label={t('start.conversation')} aria-live="polite">
          <div className="first-run-bubble" data-role="user" dir="auto">{asked}</div>
          <div className="first-run-bubble" data-role="assistant" dir="auto" aria-busy={reply.status === 'waiting' || reply.status === 'streaming'}>
            {reply.status === 'waiting' ? <span className="first-run-typing" aria-label={t('start.loadingModel')}>{t('start.thinking')}<span>.</span><span>.</span><span>.</span></span> : reply.text}
            {reply.status === 'failed' && <Notice tone="error" role="alert">{reply.error}</Notice>}
            {reply.status === 'done' && <small className="first-run-meta">{selectedModel?.name}{reply.firstTokenMs !== undefined && t('start.metaFirstWord', { n: (reply.firstTokenMs / 1000).toFixed(1) })}{reply.usage && t('start.metaTokens', { n: String(reply.usage.completion_tokens) })}{reply.totalMs && reply.usage ? t('start.metaRate', { n: (reply.usage.completion_tokens / (reply.totalMs / 1000)).toFixed(1) }) : ''}</small>}
          </div>
        </div>}
        {available.length > 1 && <Select label={t('start.modelLabel')} value={selected} onChange={e => setSelected(e.target.value)} options={available.map(m => ({ value: m.id, label: m.name }))} />}
        {!asked && <div className="first-run-suggestions" role="group" aria-label={t('start.suggested')}>
          {STARTER_PROMPTS.map(text => <Button key={text} type="button" variant="secondary" size="sm" disabled={!selectedModel || reply.status === 'waiting' || reply.status === 'streaming'} onClick={() => void send(undefined, text)}><span dir="auto">{text}</span></Button>)}
        </div>}
        <form className="first-run-composer" onSubmit={send}>
          <MultilineField aria-label={t('start.message')} placeholder={selectedModel ? t('start.messageModel', { name: selectedModel.name }) : t('start.messageYourModel')} rows={2} value={prompt}
            onChange={e => setPrompt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void send(); } }} />
          <Button type="submit" variant="primary" icon aria-label={t('start.send')} disabled={!prompt.trim() || !selectedModel || reply.status === 'waiting' || reply.status === 'streaming'}><ArrowUp size={16} aria-hidden="true" /></Button>
        </form>
      </Step>

      <Step step="tune" open={open('tune')} done={done('tune')} icon={<Flame size={16} />} title={t('start.tune')}
        summary={!open('tune') ? <span className="muted">{t('start.tuneSummary')}</span> : undefined}>
        <p>{t('start.tuneBody', { model: options?.model.name ?? t('start.recommendedModel') })}</p>
        <div className="first-run-actions">
          <Button type="button" variant="primary" onClick={() => { try { sessionStorage.setItem('modelanvil_starter_dataset', 'voice'); } catch { /* storage blocked */ } mark('fineTuneAt'); onNavigate('Training'); }}>{t('start.trySample')} <ArrowRight size={16} aria-hidden="true" /></Button>
          <Button type="button" variant="secondary" onClick={() => { mark('fineTuneAt'); onNavigate('Training'); }}>{t('start.ownExamples')}</Button>
          <Button type="button" variant="quiet" onClick={() => onNavigate('Chat')}>{t('start.keepChatting')}</Button>
        </div>
      </Step>
    </ol>



    <footer className="first-run-footer">
      {record.dismissed
        ? <Button type="button" variant="quiet" size="sm" onClick={() => dismiss(false)}>{t('start.showAgain')}</Button>
        : <Button type="button" variant="quiet" size="sm" onClick={() => { dismiss(true); onNavigate('Overview'); }}><X size={14} aria-hidden="true" /> {finished ? t('start.close') : t('start.skip')}</Button>}
    </footer>
  </div>;
}
