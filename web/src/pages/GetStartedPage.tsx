import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { ArrowRight, ArrowUp, Check, Copy, Cpu, Flame, LoaderCircle, MessageSquare, Package, Sparkles, Timer, X } from 'lucide-react';
import { Badge, Button, MultilineField, Notice, Select } from '../components/ui';
import { apiRequest, errorMessage, getActiveProjectId } from '../api/client';
import { streamCompletion, type LocalModel, type TokenUsage } from '../api/inference';
import type { GuidedOptions } from '../api/guided-training';
import { STARTER_PROMPTS, chatModels, currentStep, deviceLabel, firstRunKey, formatClock, formatDuration, markFirstRun, memoryLabel, parameterLabel, preferredDevice, readFirstRun, stepIndex, type FirstRunRecord, type FirstRunStep } from '../api/first-run';
import { DesktopRuntimeSetup } from '../components/DesktopRuntimeSetup';
import './get-started.css';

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
      <h2>{title}{done && <span className="wb-sr-only"> (done)</span>}</h2>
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
      {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}{copied ? 'Copied' : 'Copy'}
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
      if (list && !list.length) setSetupError('The model is registered but is not ready for chat yet. It will appear here as soon as your computer has loaded it.');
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
  const open = (s: FirstRunStep) => !loading && s === step;
  const done = (s: FirstRunStep) => stepIndex(s) < stepIndex(step) || (s === 'tune' && Boolean(record.fineTuneAt));
  const selectedModel = available.find(m => m.id === selected);

  return <div className="first-run">
    <header className="first-run-hero">
      <div>
        <p className="first-run-eyebrow"><Sparkles size={14} aria-hidden="true" /> Get started</p>
        <h1>{finished ? 'Your model is talking.' : 'From zero to your first reply in a few minutes.'}</h1>
        <p>{finished ? `You went from sign-up to a working model in ${formatDuration(elapsed)}. Keep chatting below or in the Playground, or teach the model your own style with a fine-tune.`
          : 'ModelAnvil checks your computer, sets up a model that fits it, and lets you chat with it right here. Nothing leaves this machine.'}</p>
      </div>
      <div className="first-run-clock" data-finished={finished || undefined} aria-live="off">
        <Timer size={16} aria-hidden="true" />
        <span><small>{finished ? 'First reply after' : 'Setup time'}</small><strong>{finished ? formatDuration(elapsed) : formatClock(elapsed)}</strong></span>
      </div>
    </header>

    {loading && <p className="first-run-loading"><LoaderCircle size={16} className="feedback-spinner" aria-hidden="true" /> Checking your computer…</p>}

    <ol className="first-run-steps" aria-label="Setup steps">
      <Step step="computer" open={open('computer')} done={done('computer') || ready} icon={<Cpu size={16} />} title="Check your computer"
        summary={ready ? <span className="first-run-facts">
          <Badge tone="success">Ready</Badge>
          <span><small>Accelerator</small>{deviceLabel(options?.compute.device)}</span>
          <span><small>Memory</small>{memoryLabel(options?.compute.memory_bytes)}</span>
          {record.computerAt && <span><small>Detected after</small>{formatDuration(record.computerAt - record.startedAt)}</span>}
        </span> : !open('computer') && hasModel ? <span className="muted">The training service is offline, but you already have a model to chat with.</span> : undefined}>
        {options?.compute.desktop_runtime ? <>
          {/* The desktop app runs the service itself; it may only need the training runtime. */}
          <p>{options.compute.message}</p>
          <DesktopRuntimeSetup token={token} runtime={options.compute.desktop_runtime} />
          {options.compute.desktop_runtime.state === 'installed' && <p className="first-run-waiting" role="status"><LoaderCircle size={14} className="feedback-spinner" aria-hidden="true" /> Waiting for your computer. This step finishes by itself.</p>}
        </> : <>
          <p>ModelAnvil runs models with a small service on this computer. Start it in a terminal from the ModelAnvil folder:</p>
          <CopyCommand command={START_COMMAND} />
          <p className="first-run-waiting" role="status"><LoaderCircle size={14} className="feedback-spinner" aria-hidden="true" /> Waiting for your computer. This step finishes by itself once the service is running.</p>
          {options && !options.compute.available && options.compute.message && !options.compute.message.includes('run_local') && <Notice tone="caution" as="p">{options.compute.message}</Notice>}
        </>}
        {optionsError && <Notice tone="error" role="alert">{optionsError}</Notice>}
      </Step>

      <Step step="model" open={open('model')} done={done('model') || hasModel} icon={<Package size={16} />} title="Get a model that fits"
        summary={hasModel ? <span className="first-run-facts">
          <Badge tone="success">Ready</Badge>
          <span><small>Model</small>{available.length === 1 ? available[0].name : `${available.length} models`}</span>
          {record.modelAt && <span><small>Ready after</small>{formatDuration(record.modelAt - record.startedAt)}</span>}
        </span> : undefined}>
        {options && <div className="first-run-model">
          <div className="first-run-model-head"><strong>{options.model.name}</strong><Badge tone="info">Recommended for this computer</Badge></div>
          <p>{options.model.description}</p>
          <p className="muted">{parameterLabel(options.model.parameters)} · {options.model.license} license · fits this computer ({deviceLabel(options.compute.device)}, {memoryLabel(options.compute.memory_bytes)})</p>
          <div className="first-run-actions">
            <Button type="button" variant="primary" size="lg" disabled={setupBusy || !ready} onClick={() => void setUpModel()}>
              {setupBusy ? <><LoaderCircle size={16} className="feedback-spinner" aria-hidden="true" /> Setting up…</> : <>Set up this model <ArrowRight size={16} aria-hidden="true" /></>}
            </Button>
            <Button type="button" variant="quiet" onClick={() => onNavigate('Models')}>Choose a different model</Button>
          </div>
        </div>}
        {setupError && <Notice tone="error" role="alert">{setupError}</Notice>}
        {modelsError && <Notice tone="error" role="alert">{modelsError}</Notice>}
      </Step>

      <Step step="chat" open={!loading && hasModel && (step === 'chat' || step === 'tune')} done={done('chat') || replied} icon={<MessageSquare size={16} />} title="Say hello"
        summary={replied ? <span className="first-run-facts">
          <Badge tone="success">Done</Badge>
          <span><small>First reply after</small>{formatDuration((record.replyAt ?? 0) - record.startedAt)}</span>
          {reply.firstTokenMs !== undefined && <span><small>First word in</small>{(reply.firstTokenMs / 1000).toFixed(1)} s</span>}
        </span> : undefined}>
        {(asked || reply.status !== 'idle') && <div className="first-run-transcript" aria-label="Your first conversation" aria-live="polite">
          <div className="first-run-bubble" data-role="user">{asked}</div>
          <div className="first-run-bubble" data-role="assistant" aria-busy={reply.status === 'waiting' || reply.status === 'streaming'}>
            {reply.status === 'waiting' ? <span className="first-run-typing" aria-label="Loading the model">Loading the model and thinking<span>.</span><span>.</span><span>.</span></span> : reply.text}
            {reply.status === 'failed' && <Notice tone="error" role="alert">{reply.error}</Notice>}
            {reply.status === 'done' && <small className="first-run-meta">{selectedModel?.name}{reply.firstTokenMs !== undefined && ` · first word in ${(reply.firstTokenMs / 1000).toFixed(1)} s`}{reply.usage && ` · ${reply.usage.completion_tokens} tokens`}{reply.totalMs && reply.usage ? ` · ${(reply.usage.completion_tokens / (reply.totalMs / 1000)).toFixed(1)} tokens/s` : ''}</small>}
          </div>
        </div>}
        {available.length > 1 && <Select label="Model" value={selected} onChange={e => setSelected(e.target.value)} options={available.map(m => ({ value: m.id, label: m.name }))} />}
        {!asked && <div className="first-run-suggestions" role="group" aria-label="Suggested prompts">
          {STARTER_PROMPTS.map(text => <Button key={text} type="button" variant="secondary" size="sm" disabled={!selectedModel || reply.status === 'waiting' || reply.status === 'streaming'} onClick={() => void send(undefined, text)}>{text}</Button>)}
        </div>}
        <form className="first-run-composer" onSubmit={send}>
          <MultilineField aria-label="Message" placeholder={selectedModel ? `Message ${selectedModel.name}…` : 'Message your model…'} rows={2} value={prompt}
            onChange={e => setPrompt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void send(); } }} />
          <Button type="submit" variant="primary" icon aria-label="Send" disabled={!prompt.trim() || !selectedModel || reply.status === 'waiting' || reply.status === 'streaming'}><ArrowUp size={16} aria-hidden="true" /></Button>
        </form>
      </Step>

      <Step step="tune" open={open('tune')} done={done('tune')} icon={<Flame size={16} />} title="Make it yours (optional)"
        summary={!open('tune') ? <span className="muted">Fine-tune the model on your own examples so it answers your way.</span> : undefined}>
        <p>Fine-tuning teaches the model from examples of the answers you want. A first run on {options?.model.name ?? 'the recommended model'} takes a few minutes on this computer. No data yet? The sample teaches the model a friendly tone with a sign-off you can spot in chat afterwards.</p>
        <div className="first-run-actions">
          <Button type="button" variant="primary" onClick={() => { try { sessionStorage.setItem('modelanvil_starter_dataset', 'voice'); } catch { /* storage blocked */ } mark('fineTuneAt'); onNavigate('Training'); }}>Try it with a sample dataset <ArrowRight size={16} aria-hidden="true" /></Button>
          <Button type="button" variant="secondary" onClick={() => { mark('fineTuneAt'); onNavigate('Training'); }}>Use my own examples</Button>
          <Button type="button" variant="quiet" onClick={() => onNavigate('Chat')}>Keep chatting in the Playground</Button>
        </div>
      </Step>
    </ol>



    <footer className="first-run-footer">
      {record.dismissed
        ? <Button type="button" variant="quiet" size="sm" onClick={() => dismiss(false)}>Show this guide on the overview again</Button>
        : <Button type="button" variant="quiet" size="sm" onClick={() => { dismiss(true); onNavigate('Overview'); }}><X size={14} aria-hidden="true" /> {finished ? 'Close the guide' : 'Skip for now'}</Button>}
    </footer>
  </div>;
}
