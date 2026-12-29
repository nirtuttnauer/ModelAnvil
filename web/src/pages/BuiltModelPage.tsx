import { useCallback, useEffect, useRef, useState } from 'react';
import { Button, LinkButton, Notice, Section } from '../components/ui';
import { ResourceState } from '../components/shared/ResourceState';
import { useReviewOnly } from '../components/access/Access';
import { BuildProgress } from '../components/models/BuildProgress';
import { CurrentModel, SameName } from '../components/built/CurrentModel';
import { ModelFixes } from '../components/models/ModelFixes';
import { UseModel } from '../components/built/UseModel';
import { ModelVersions } from '../components/built/ModelVersions';
import { ModelTimeline } from '../components/built/ModelTimeline';
import { VersionDetails } from '../components/built/VersionDetails';
import { RenameModel } from '../components/built/RenameModel';
import { ModelStates } from '../components/built/BuiltModelList';
import { errorMessage } from '../api/client';
import { modelHash, parseModelRoute, readBuiltModel, startingVersion, type BuiltModelDetail } from '../api/built-models';
import { isActive, readBuild } from '../api/model-builds';
import { t } from '../i18n';
import './styles/built-model.css';

const REFRESH_MS = 15_000;

/** One model a person built: what apps get, how good the open version is, and every version of it. */
export function BuiltModelPage({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [route, setRoute] = useState(() => parseModelRoute(window.location.hash));
  const [model, setModel] = useState<BuiltModelDetail | null>(null);
  const [error, setError] = useState(''), [tick, setTick] = useState(0);
  const [example, setExample] = useState('');
  const reviewOnly = useReviewOnly();
  const reload = useCallback(() => setTick(value => value + 1), []);

  useEffect(() => {
    const changed = () => { const next = parseModelRoute(window.location.hash); if (next) setRoute(next); };
    window.addEventListener('hashchange', changed);
    return () => window.removeEventListener('hashchange', changed);
  }, []);

  const build = route && 'build' in route ? route.build : '', id = route && 'model' in route ? route.model : '', asked = route && 'model' in route ? route.version : null;

  // A link that only knows a build becomes the address of its model and version, so a reload and Back stay on it.
  useEffect(() => {
    if (!build) return;
    const controller = new AbortController();
    setError('');
    readBuild(token, build, controller.signal).then(({ model: home }) => {
      if (controller.signal.aborted) return;
      window.history.replaceState(window.history.state, '', modelHash(home.id, home.version));
      setRoute({ model: home.id, version: home.version });
    }).catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, build, tick]);

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    readBuiltModel(token, id, controller.signal).then(next => { if (!controller.signal.aborted) { setModel(next); setError(''); } })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, id, refreshKey, tick]);

  useEffect(() => setExample(''), [id]);

  const known = model?.model_id === id ? model : null;
  // The result that was open while it waited stays where it is after the choice, so the page doesn't jump under the reader.
  const chosenHere = useRef<string | null>(null);
  /** The build whose choice the reader asked to go to, and how often. Its result may still be loading. */
  const [toChoice, setToChoice] = useState({ build: '', asked: 0 });
  const moving = !!known?.versions.some(version => isActive(version.status));
  useEffect(() => {
    if (!moving) return;
    const timer = window.setInterval(reload, REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [moving, reload]);

  const start = known ? startingVersion(known) : null;
  const shown = known?.versions.find(version => version.version === asked) ?? start;
  // Choosing another version takes the reader to it. The first one is already at the top of the page.
  const first = useRef<string | null>(null);
  const shownBuild = shown?.build_id;
  useEffect(() => {
    if (!shownBuild) return;
    if (first.current && first.current !== shownBuild) requestAnimationFrame(() => document.getElementById(`model-version-${shownBuild}`)?.focus());
    first.current = shownBuild;
  }, [shownBuild]);

  useEffect(() => { if (shown && known?.waiting_version === shown.version) chosenHere.current = shown.build_id; }, [known, shown]);

  if (!route) return <Notice><span>{t('built.missing')}</span> <LinkButton href="#models">{t('built.back')}</LinkButton></Notice>;
  if (!known || !shown) return <ResourceState loading={!error} error={error} onRetry={reload} />;

  const active = isActive(shown.status);
  const work = <Section title={t(active ? 'built.progress' : shown.status === 'completed' ? 'built.results' : 'built.stopped')}>
    <div id={`model-version-${shown.build_id}`} tabIndex={-1} className="model-version-shown">
      <BuildProgress key={shown.build_id} token={token} buildId={shown.build_id} title={t('built.version', { version: shown.version })} appName={known.app_name} live={shown.live} toChoice={toChoice.build === shown.build_id ? toChoice.asked : 0} onChange={reload}
        onDeleted={() => { window.location.hash = known.versions.length > 1 ? modelHash(known.model_id) : '#models'; reload(); }} />
    </div>
  </Section>;
  const choosing = known.waiting_version, workFirst = shown.status !== 'completed' || shown.version === choosing || chosenHere.current === shown.build_id;
  return <div className="built-model">
    <header className="model-head">
      <div>
        <h2 dir="auto">{known.name}</h2>
        <ModelStates model={known} />
        {!reviewOnly && <RenameModel key={known.model_id} model={known} token={token} onRenamed={next => { setModel(next); setTick(value => value + 1); }} />}
        <LinkButton variant="quiet" size="sm" href={reviewOnly ? '#overview' : '#models'}>{t(reviewOnly ? 'built.backOverview' : 'built.back')}</LinkButton>
      </div>
      {known.description && <p><bdi>{known.description}</bdi></p>}
      <p className="muted">{t('built.appName')}: <code>{known.app_name}</code></p>
    </header>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {asked !== null && asked !== shown.version && <Notice tone="caution" as="p">{t('built.noVersion', { version: asked, shown: shown.version })}</Notice>}
    {choosing !== null && <Notice tone="caution"><span><strong>{t('improve.waiting', { version: choosing })}</strong>
      {known.live && <> {t(known.live.version ? 'improve.waitingLive' : 'improve.waitingOther', { version: known.live.version ?? '' })}</>}</span>{' '}
      {choosing !== shown.version ? <LinkButton variant="primary" size="sm" href={modelHash(known.model_id, choosing)}>{t(reviewOnly ? 'improve.seeResult' : 'improve.seeAndChoose')}</LinkButton>
        : <Button type="button" size="sm" onClick={() => setToChoice(({ asked: before }) => ({ build: shown.build_id, asked: before + 1 }))}>{t('improve.toChoice')}</Button>}</Notice>}
    {/* A version that is being built, waits or stopped comes first: it is what a person can act on. */}
    {workFirst && work}
    <CurrentModel model={known} shown={shown} token={token} onAsked={setExample} />
    {!workFirst && work}
    {known.live && !reviewOnly && <UseModel model={known} token={token} example={example} onChange={reload} />}
    {known.versions.some(version => version.status === 'completed') && <ModelFixes token={token} modelId={known.model_id} refreshKey={tick}
      onStarted={build => { window.location.hash = modelHash(build.model.id, build.model.version); reload(); }} />}
    <ModelVersions model={known} shown={shown.version} />
    <ModelTimeline key={`timeline-${known.model_id}`} model={known} shown={shown.version} />
    <SameName key={known.same_name[0]?.model_id} model={known} token={token} onJoined={next => { setModel(next); window.location.hash = modelHash(next.model_id); }} />
    <VersionDetails key={`details-${shown.build_id}`} version={shown} token={token} />
  </div>;
}
