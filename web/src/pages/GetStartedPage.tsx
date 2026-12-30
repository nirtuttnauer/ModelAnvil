import { shownModel } from '../api/model-names';
import { useEffect, useState, type ReactNode } from 'react';
import { ArrowRight, Check, Cpu, LoaderCircle, Moon, Package, Sparkles, X } from 'lucide-react';
import { Badge, Button, CommandLine, LinkButton, Notice } from '../components/ui';
import { apiRequest, errorMessage, getActiveProjectId } from '../api/client';
import { pickText } from '../api/model-hub';
import { nextBuildAction } from '../api/improvement';
import { canWrite, chatModels, deviceLabel, dismissGuide, guideDismissed, memoryLabel, parameterLabel, resultReadyAt, stepIndex, type GuideStep } from '../api/first-run';
import { readBuild, type BuildDetail, type BuildSummary } from '../api/model-builds';
import { BUILD_MODEL_HASH } from '../api/model-spec';
import { useReviewOnly } from '../components/access/Access';
import { DescribeModel } from '../components/models/DescribeModel';
import { useGuide } from '../components/overview/useGuide';
import { DesktopRuntimeSetup } from '../components/training/DesktopRuntimeSetup';
import { StarterModelSetup } from '../components/training/StarterModelSetup';
import { getLocale, t, tp } from '../i18n';
import './styles/get-started.css';

const START_COMMAND = 'python manage.py run_local';
/** #get-started?new=1 opens the start of another build, whatever was built before. */
const asksForNew = () => new URLSearchParams(window.location.hash.split('?')[1]).has('new');

function Step({ step, open, done, icon, title, summary, children }: { step: GuideStep; open: boolean; done: boolean; icon: ReactNode; title: string; summary?: ReactNode; children?: ReactNode }) {
  return <li className="first-run-step" data-state={done ? 'done' : open ? 'open' : 'waiting'} aria-current={open ? 'step' : undefined} id={`first-run-${step}`}>
    <span className="first-run-marker" aria-hidden="true">{done ? <Check size={16} strokeWidth={2.5} /> : icon}</span>
    <div className="first-run-body">
      <h2>{title}{done && <span className="sr-only">{t('start.done')}</span>}</h2>
      {summary && <div className="first-run-summary">{summary}</div>}
      {open && children && <div className="first-run-content">{children}</div>}
    </div>
  </li>;
}

/** "today at 14:30" in the reader's language, or with the day when it is another one. */
function clock(at: number): string {
  const sameDay = new Date(at).toDateString() === new Date().toDateString();
  return new Date(at).toLocaleString(getLocale(), { ...(sameDay ? {} : { weekday: 'long' }), hour: 'numeric', minute: '2-digit' });
}

/** The end of the guide: a build exists, when to come back to it, and the way to its own page. */
function BuildStep({ token, build, canChat }: { token: string; build: BuildSummary; canChat: boolean }) {
  const [detail, setDetail] = useState<BuildDetail | null>('test_ready_at' in build ? build as BuildDetail : null);
  useEffect(() => {
    const controller = new AbortController();
    readBuild(token, build.build_id, controller.signal).then(value => { if (!controller.signal.aborted) setDetail(value); }).catch(() => undefined);
    return () => controller.abort();
  }, [token, build.build_id, build.status, build.step]);
  const action = nextBuildAction(build);
  const running = build.status === 'queued' || build.status === 'running';
  const testAt = running && build.review === 'me' && detail?.test_ready_at ? Date.parse(detail.test_ready_at) : null;
  const resultAt = running && !testAt && detail ? resultReadyAt(detail) : null;
  return <>
    <p>{action.description}</p>
    {running && <p className="first-run-return" role="status"><Moon size={16} aria-hidden="true" />
      <strong>{testAt ? t('start.backForTest', { time: clock(testAt) }) : resultAt ? t('start.backForResult', { time: clock(resultAt) }) : t('start.backLater')}</strong></p>}
    <div className="first-run-actions">
      <LinkButton variant="primary" size="lg" href={action.href}>{action.label} <ArrowRight size={16} aria-hidden="true" /></LinkButton>
      <LinkButton variant="quiet" href={BUILD_MODEL_HASH}>{t('start.another')}</LinkButton>
      {canChat && <LinkButton variant="quiet" href="#chat">{t('start.tryChat')}</LinkButton>}
    </div>
  </>;
}

/** The one guide to a first model: check the computer, get a model that can write, say what yours should do, then follow the build. */
export function GetStartedPage({ token, onNavigate }: { token: string; onNavigate: (page: string) => void }) {
  const project = getActiveProjectId();
  const reviewOnly = useReviewOnly();
  const [again, setAgain] = useState(asksForNew);
  const [dismissed, setDismissed] = useState(() => guideDismissed(project));
  const [setupBusy, setSetupBusy] = useState(false);
  const [setupError, setSetupError] = useState('');
  const { step, build, options, models, errors, loading, loadModels, started } = useGuide(token, { again });

  useEffect(() => {
    const changed = () => setAgain(asksForNew());
    window.addEventListener('hashchange', changed);
    return () => window.removeEventListener('hashchange', changed);
  }, []);

  async function setUpModel() {
    if (!options) return;
    setSetupBusy(true); setSetupError('');
    try {
      await apiRequest('/api/v1/fine-tuning/setup/', token, { method: 'POST', body: JSON.stringify({ model: options.model.id }) });
      await loadModels();
    } catch (e) { setSetupError(errorMessage(e)); }
    finally { setSetupBusy(false); }
  }
  function follow(value: BuildDetail) {
    started(value);
    window.history.replaceState(null, '', '#get-started');
    setAgain(false);
    requestAnimationFrame(() => document.getElementById('first-run-build')?.scrollIntoView({ block: 'center' }));
  }
  function hide(value: boolean) { dismissGuide(project, value); setDismissed(value); }

  const ready = !!options?.compute.available;
  const here = chatModels(models ?? []);
  const able = (models ?? []).filter(canWrite), local = able.filter(model => model.owned_by !== 'external-provider');
  const writers = local.length ? local : able;
  const open = (name: GuideStep) => !loading && name === step;
  const past = (name: GuideStep) => !loading && stepIndex(name) < stepIndex(step);
  const desktop = options?.compute.desktop_runtime, starter = options?.compute.starter_model;
  const skipModel = <LinkButton variant="quiet" href={BUILD_MODEL_HASH}>{t('start.goOn')}</LinkButton>;

  if (reviewOnly) return <div className="first-run"><header className="first-run-hero"><div><h1>{t('start.title')}</h1><p>{t('start.reviewOnly')}</p></div></header></div>;
  return <div className="first-run">
    <header className="first-run-hero">
      <div>
        <p className="first-run-eyebrow"><Sparkles size={14} aria-hidden="true" /> {t('start.eyebrow')}</p>
        <h1>{build && !loading ? nextBuildAction(build).title : t(again ? 'start.titleAgain' : 'start.title')}</h1>
        <p>{t(build && !loading ? 'start.leadBuild' : 'start.lead')}</p>
      </div>
    </header>

    {loading && !errors.builds && <p className="first-run-loading" role="status"><LoaderCircle size={16} className="feedback-spinner" aria-hidden="true" /> {t('start.checking')}</p>}
    {errors.builds && <Notice tone="error" role="alert">{errors.builds}</Notice>}

    <ol className="first-run-steps" aria-label={t('start.steps')}>
      <Step step="computer" open={open('computer')} done={ready || build?.status === 'completed'} icon={<Cpu size={16} />} title={t('start.step.computer')}
        summary={ready ? <span className="first-run-facts">
          <Badge tone="success">{t('start.ready')}</Badge>
          <span><small>{t('start.accelerator')}</small>{deviceLabel(options?.compute.device)}</span>
          <span><small>{t('start.memory')}</small>{memoryLabel(options?.compute.memory_bytes)}</span>
        </span> : past('computer') && options && build?.status !== 'completed' ? <span className="muted">{t(again ? 'start.notReadyYet' : 'start.trainingWaits')}</span> : undefined}>
        {starter ? <StarterModelSetup token={token} starter={starter} /> : desktop ? <>
          {/* The desktop app runs the service itself; it may only need the training runtime. */}
          <p>{options.compute.message}</p>
          <DesktopRuntimeSetup token={token} runtime={desktop} />
          {desktop.support !== 'ready' && desktop.state !== 'installed' && <div data-ui="actions"><LinkButton href="#models?tab=discover">{t('start.browseChatModels')}</LinkButton></div>}
          {desktop.state === 'installed' && <p className="first-run-waiting" role="status"><LoaderCircle size={14} className="feedback-spinner" aria-hidden="true" /> {t('start.waitingDesktop')}</p>}
        </> : <>
          <p>{t('start.runService')}</p>
          <CommandLine command={START_COMMAND} className="first-run-command" />
          <p className="first-run-waiting" role="status"><LoaderCircle size={14} className="feedback-spinner" aria-hidden="true" /> {t('start.waitingService')}</p>
          {options?.compute.message && !options.compute.message.includes('run_local') && <Notice tone="caution" as="p">{options.compute.message}</Notice>}
        </>}
        {errors.options && <Notice tone="error" role="alert">{errors.options}</Notice>}
        <div className="first-run-actions"><LinkButton variant="quiet" href={BUILD_MODEL_HASH}>{t('start.planMeanwhile')}</LinkButton></div>
      </Step>

      <Step step="model" open={open('model')} done={writers.length > 0} icon={<Package size={16} />} title={t('start.step.model')}
        summary={writers.length ? <span className="first-run-facts">
          <Badge tone="success">{t('start.ready')}</Badge>
          <span><small>{t('start.modelLabel')}</small>{writers.length === 1 ? shownModel(writers[0]) : tp('start.modelCount', writers.length)}</span>
        </span> : past('model') && models ? <span className="muted">{t('start.noWriter')}</span> : undefined}>
        <p>{t('start.modelWhy')}</p>
        {options && <div className="first-run-model">
          <div className="first-run-model-head"><strong>{options.model.name}</strong><Badge tone="info">{t('start.recommended')}</Badge></div>
          <p dir="auto">{pickText(options.model.description)}</p>
          <p className="muted">{t('start.modelFacts', { params: parameterLabel(options.model.parameters), license: options.model.license, device: deviceLabel(options.compute.device), memory: memoryLabel(options.compute.memory_bytes) })}</p>
          <div className="first-run-actions">
            <Button type="button" variant="primary" size="lg" disabled={setupBusy || !ready} onClick={() => void setUpModel()}>
              {setupBusy ? <><LoaderCircle size={16} className="feedback-spinner" aria-hidden="true" /> {t('start.settingUp')}</> : <>{t('start.setUp')} <ArrowRight size={16} aria-hidden="true" /></>}
            </Button>
            <LinkButton variant="quiet" href="#models?tab=discover">{t('start.otherModel')}</LinkButton>
            {skipModel}
          </div>
        </div>}
        {setupError && <Notice tone="error" role="alert">{setupError}</Notice>}
        {errors.models && <Notice tone="error" role="alert">{errors.models}</Notice>}
      </Step>

      <Step step="start" open={open('start')} done={past('start')} icon={<Sparkles size={16} />} title={t('start.step.start')}
        summary={!open('start') && !past('start') ? <span className="muted">{t('start.startSummary')}</span> : undefined}>
        <DescribeModel token={token} onStarted={follow} />
      </Step>

      <Step step="build" open={open('build')} done={open('build') && build?.status === 'completed'} icon={<Moon size={16} />} title={t('start.step.build')}
        summary={!open('build') ? <span className="muted">{t('start.buildSummary')}</span> : undefined}>
        {build && <BuildStep key={build.build_id} token={token} build={build} canChat={here.length > 0} />}
      </Step>
    </ol>

    <footer className="first-run-footer">
      {/* Labeling needs no model, so it is open from the first step. */}
      {!loading && step !== 'build' && <Button type="button" variant="quiet" size="sm" onClick={() => onNavigate('Annotation')}>{t('ann.openLabeling')}</Button>}
      {step === 'build' ? <Button type="button" variant="quiet" size="sm" onClick={() => onNavigate('Overview')}>{t('start.close')}</Button>
        : dismissed ? <Button type="button" variant="quiet" size="sm" onClick={() => hide(false)}>{t('start.showAgain')}</Button>
        : <Button type="button" variant="quiet" size="sm" onClick={() => { hide(true); onNavigate('Overview'); }}><X size={14} aria-hidden="true" /> {t('start.skip')}</Button>}
    </footer>
  </div>;
}
