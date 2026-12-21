import { useEffect, useRef, useState } from 'react';
import { BookOpen, ChartNoAxesColumn, Download, FileJson, FlaskConical, LayoutPanelTop, PackageCheck, ShieldCheck, SlidersHorizontal, Terminal, Upload, Wrench } from 'lucide-react';
import { Badge, Button, CommandLine, Dialog, MultilineControl, Notice, Section, SegmentedControl, Stat, StatRow, StatusBadge } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { errorMessage } from '../api/client';
import {
  PERMISSION_LABELS, RECIPE_LABELS, contributionSummary, downloadStarter, pluginKind, installAllBundled, installBundled, installUpload, listPlugins, sampleArguments, setPluginEnabled, testPluginTool, uninstallPlugin,
  type CatalogPlugin, type InstalledPlugin, type PluginKind, type PluginListing, type PluginReview,
} from '../api/plugins';
import { t, tp } from '../i18n';
import './styles/plugins.css';

const placementLabel = (placement: string) => ({ overview: t('plug.place.overview'), evaluation: t('plug.place.evaluation'), recipes: t('plug.place.recipes'), training: t('plug.place.training') } as Record<string, string>)[placement] ?? placement;

// Getters so each label reads the active language.
const KIND_META: Record<PluginKind, { label: string; icon: typeof Wrench }> = {
  metrics: { get label() { return t('plug.kind.metrics'); }, icon: ChartNoAxesColumn },
  tools: { get label() { return t('plug.kind.tools'); }, icon: Wrench },
  training: { get label() { return t('plug.kind.training'); }, icon: SlidersHorizontal },
  recipes: { get label() { return t('plug.kind.recipes'); }, icon: BookOpen },
};
function PluginMark({ review, muted }: { review: PluginReview; muted?: boolean }) {
  const kind = pluginKind(review);
  const Icon = kind === 'recipes' && !review.recipes.length ? LayoutPanelTop : KIND_META[kind].icon;
  return <span className="plugin-mark" data-kind={kind} data-muted={muted || undefined} aria-hidden="true"><Icon size={18} /></span>;
}

function ContributionChips({ review }: { review: PluginReview }) {
  const chips = [
    { icon: Wrench, count: review.tools.length, key: 'tool' },
    { icon: BookOpen, count: review.recipes.length, key: 'recipe' },
    { icon: ChartNoAxesColumn, count: review.metrics.length, key: 'metric' },
    { icon: SlidersHorizontal, count: review.training_presets?.length ?? 0, key: 'preset' },
    { icon: LayoutPanelTop, count: review.panels.length, key: 'panel' },
  ].filter(chip => chip.count);
  return <ul className="plugin-chips" aria-label={t('plug.adds')}>
    {chips.map(({ icon: Icon, count, key }) => <li key={key}><Icon size={14} aria-hidden="true" />{tp(`plug.n.${key}`, count)}</li>)}
  </ul>;
}

function Permissions({ review }: { review: PluginReview }) {
  if (!review.permissions.length) return <p className="plugin-permissions"><ShieldCheck size={14} aria-hidden="true" />{t('plug.dataOnly')}</p>;
  return <p className="plugin-permissions"><ShieldCheck size={14} aria-hidden="true" />{review.permissions.map(p => PERMISSION_LABELS[p] ?? p).join(' · ')}</p>;
}

function ToolTester({ token, plugin, tool, parameters, codeExecution }: { token: string; plugin: string; tool: string; parameters: Record<string, unknown>; codeExecution: boolean }) {
  const [text, setText] = useState(() => JSON.stringify(sampleArguments(parameters), null, 2));
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  async function run() {
    setBusy(true); setResult(null);
    try {
      const value = await testPluginTool(token, plugin, tool, JSON.parse(text));
      let pretty = value.content;
      try { pretty = JSON.stringify(JSON.parse(value.content), null, 2); } catch { /* keep raw */ }
      setResult({ ok: value.successful, text: pretty });
    } catch (e) { setResult({ ok: false, text: e instanceof SyntaxError ? t('plug.badJson') : errorMessage(e) }); }
    finally { setBusy(false); }
  }
  return <div className="plugin-tester">
    <MultilineControl label={t('plug.arguments')} rows={4} value={text} onChange={e => setText(e.target.value)} spellCheck={false} />
    <div className="plugin-tester-actions">
      <Button type="button" size="sm" disabled={busy || !codeExecution} onClick={run}><FlaskConical size={14} aria-hidden="true" />{busy ? t('plug.running') : t('plug.run')}</Button>
      {!codeExecution && <small>{t('plug.needCode')}</small>}
    </div>
    {result && <pre className="plugin-tester-result" data-ok={result.ok} aria-live="polite">{result.text}</pre>}
  </div>;
}

function ReviewDialog({ token, plugin, installed, codeExecution, canManage, onClose, onInstall }: {
  token: string; plugin: InstalledPlugin | CatalogPlugin; installed: boolean; codeExecution: boolean; canManage: boolean; onClose(): void; onInstall?(): void;
}) {
  const { review } = plugin;
  return <Dialog open size="lg" title={`${plugin.name} ${plugin.version}`} description={plugin.description} onClose={onClose}
    footer={!installed && canManage && onInstall ? <Button variant="primary" type="button" onClick={onInstall}>{t('plug.install')}</Button> : undefined}>
    <div className="plugin-review">
      <Notice tone="info"><strong>{t('plug.canDo')}</strong> <Permissions review={review} /></Notice>
      {review.tools.length > 0 && <section>
        <h3><Wrench size={16} aria-hidden="true" />{t('plug.toolsForChat')}</h3>
        <p className="plugin-boundary">{review.tools[0].boundary}</p>
        {review.tools.map(tool => <article key={tool.name} className="plugin-item">
          <header><code>{tool.name}</code></header>
          <p>{tool.description}</p>
          <p className="plugin-args">{t('plug.argsList', { list: Object.keys((tool.parameters.properties ?? {}) as object).join(', ') || t('plug.none') })}</p>
          {installed && canManage && <ToolTester token={token} plugin={plugin.id} tool={tool.name} parameters={tool.parameters} codeExecution={codeExecution} />}
        </article>)}
      </section>}
      {review.recipes.length > 0 && <section>
        <h3><BookOpen size={16} aria-hidden="true" />{t('plug.recipeTemplates')}</h3>
        <p className="plugin-boundary">{review.recipes[0].boundary}{t('plug.recipeWhere')}</p>
        {review.recipes.map(recipe => <article key={recipe.id} className="plugin-item"><header><strong>{recipe.name}</strong></header><p>{recipe.description}</p></article>)}
      </section>}
      {review.metrics.length > 0 && <section>
        <h3><ChartNoAxesColumn size={16} aria-hidden="true" />{t('plug.evalMetrics')}</h3>
        <p className="plugin-boundary">{review.metrics[0].boundary}{t('plug.metricFrozen')}</p>
        {review.metrics.map(metric => <article key={metric.id} className="plugin-item">
          <header><strong>{metric.name}</strong><Badge tone="neutral">{metric.kind.replaceAll('_', ' ')}</Badge></header>
          <p>{metric.description}</p>
        </article>)}
      </section>}
      {review.training_presets?.length > 0 && <section>
        <h3><SlidersHorizontal size={16} aria-hidden="true" />{t('plug.trainingPresets')}</h3>
        <p className="plugin-boundary">{review.training_presets[0].boundary}{t('plug.presetWhere')}</p>
        {review.training_presets.map(preset => <article key={preset.id} className="plugin-item">
          <header><strong>{preset.name}</strong>{preset.model_size && <Badge tone="neutral">{preset.model_size}</Badge>}</header>
          <p>{preset.description}</p>
          <p className="plugin-args">{RECIPE_LABELS[preset.recipe] ?? preset.recipe} · {t('plug.steps', { n: String(preset.steps) })}{preset.learning_rate !== undefined ? t('plug.lr', { n: String(preset.learning_rate) }) : ''}{preset.validation_interval !== undefined ? t('plug.validateEvery', { n: String(preset.validation_interval) }) : ''}</p>
          {preset.notes && <p className="plugin-args">{preset.notes}</p>}
        </article>)}
      </section>}
      {review.panels.length > 0 && <section>
        <h3><LayoutPanelTop size={16} aria-hidden="true" />{t('plug.panels')}</h3>
        <p className="plugin-boundary">{review.panels[0].boundary}.</p>
        {review.panels.map(panel => <article key={panel.id} className="plugin-item"><header><strong>{panel.title}</strong><Badge tone="neutral">{t('plug.onPlace', { place: placementLabel(panel.placement) })}</Badge></header></article>)}
      </section>}
      <p className="plugin-digest">{t('plug.digest')} <code>{plugin.digest.slice(0, 16)}…</code>{t('plug.digestNote')}</p>
    </div>
  </Dialog>;
}

export function PluginsPage({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [listing, setListing] = useState<PluginListing | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState<string | null>(null);
  const [reviewing, setReviewing] = useState<{ plugin: InstalledPlugin | CatalogPlugin; installed: boolean } | null>(null);
  const [confirmRemove, setConfirmRemove] = useState<InstalledPlugin | null>(null);
  const [kind, setKind] = useState<'all' | PluginKind>('all');
  const upload = useRef<HTMLInputElement>(null);

  async function reload() {
    try { setListing(await listPlugins(token)); setError(''); } catch (e) { setError(errorMessage(e)); }
  }
  useEffect(() => { void reload(); }, [token, refreshKey]); // eslint-disable-line react-hooks/exhaustive-deps

  async function act(key: string, work: () => Promise<unknown>, success: string) {
    setBusy(key); setNotice(''); setError('');
    try { await work(); setNotice(success); await reload(); } catch (e) { setError(errorMessage(e)); } finally { setBusy(null); }
  }

  const installed = listing?.installed ?? [];
  const catalog = listing?.catalog ?? [];
  const canManage = !!listing?.can_manage;
  const enabled = installed.filter(p => p.enabled);
  const count = (key: keyof Omit<PluginReview, 'permissions'>) => enabled.reduce((total, p) => total + (p.review[key]?.length ?? 0), 0);
  const notInstalled = catalog.filter(p => p.installed_version !== p.version);
  const kinds = (Object.keys(KIND_META) as PluginKind[]).map(value => ({ value, count: catalog.filter(p => pluginKind(p.review) === value).length })).filter(entry => entry.count);
  const shownCatalog = kind === 'all' ? catalog : catalog.filter(p => pluginKind(p.review) === kind);
  const installAll = () => act('all', () => installAllBundled(token), t('plug.installedAll', { n: String(catalog.length) }));
  async function saveStarter() {
    const blob = await downloadStarter(token);
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'modelanvil-plugin-starter.zip';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  const needsCode = enabled.some(p => p.review.tools.length) && listing && !listing.code_execution;

  return <div className="plugins-page">
    {installed.length > 0 && <StatRow>
      <Stat label={t('plug.stat.installed')} value={installed.length} hint={t('plug.stat.enabled', { n: String(enabled.length) })} />
      <Stat label={t('plug.kind.tools')} value={count('tools')} hint={t('plug.stat.toolsHint')} />
      <Stat label={t('plug.kind.metrics')} value={count('metrics')} hint={t('plug.stat.metricsHint')} />
      <Stat label={t('plug.trainingPresets')} value={count('training_presets')} hint={t('plug.stat.presetsHint')} />
      <Stat label={t('plug.kind.recipes')} value={count('recipes') + count('panels')} hint={`${tp('plug.n.recipe', count('recipes'))} · ${tp('plug.n.panel', count('panels'))}`} />
    </StatRow>}

    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    {needsCode && <Notice tone="caution">{t('plug.needsCodeNotice')}</Notice>}

    <Section title={t('plug.installed')} description={t('plug.installedHint')}
      actions={canManage && <>
        <input ref={upload} type="file" accept=".zip,application/zip" hidden onChange={e => {
          const file = e.target.files?.[0]; e.target.value = '';
          if (file) void act('upload', () => installUpload(token, file), t('plug.installedFile', { name: file.name }));
        }} />
        <Button type="button" disabled={busy !== null} onClick={() => upload.current?.click()}><Upload size={16} aria-hidden="true" />{busy === 'upload' ? t('plug.checking') : t('plug.upload')}</Button>
      </>}>
      {listing && !installed.length && <EmptyState kind="plugins" title={t('plug.empty')} description={t('plug.emptyHint')}
        action={canManage && notInstalled.length > 0 ? <Button type="button" size="sm" variant="primary" disabled={busy !== null} onClick={installAll}><PackageCheck size={14} aria-hidden="true" />{busy === 'all' ? t('plug.installing') : t('plug.installAllN', { n: String(notInstalled.length) })}</Button> : undefined} />}
      {installed.length > 0 && <div className="plugin-grid">
        {installed.map(plugin => <article key={plugin.id} className="plugin-card" data-enabled={plugin.enabled}>
          <header>
            <PluginMark review={plugin.review} muted={!plugin.enabled} />
            <div>
              <h3>{plugin.name}</h3>
              <p className="plugin-meta">v{plugin.version} · {plugin.source === 'upload' ? t('plug.uploaded') : t('plug.bundled')}{plugin.author ? ` · ${plugin.author}` : ''}</p>
            </div>
            <StatusBadge status={plugin.enabled ? 'enabled' : 'disabled'} tone={plugin.enabled ? 'success' : 'neutral'} label={plugin.enabled ? t('plug.on') : t('plug.off')} />
          </header>
          <p className="plugin-description" dir="auto">{plugin.description}</p>
          <ContributionChips review={plugin.review} />
          <Permissions review={plugin.review} />
          <div className="plugin-actions">
            {canManage && <Button type="button" size="sm" variant="secondary" disabled={busy !== null}
              onClick={() => act(plugin.id, () => setPluginEnabled(token, plugin.id, !plugin.enabled), t(plugin.enabled ? 'plug.isOff' : 'plug.isOn', { name: plugin.name }))}>
              {plugin.enabled ? t('plug.turnOff') : t('plug.turnOn')}</Button>}
            <Button type="button" size="sm" variant="quiet" onClick={() => setReviewing({ plugin, installed: true })}>{t('plug.review')}</Button>
            {canManage && <Button type="button" size="sm" variant="quiet" className="plugin-remove" disabled={busy !== null} onClick={() => setConfirmRemove(plugin)}>{t('plug.uninstall')}</Button>}
          </div>
        </article>)}
      </div>}
    </Section>

    <Section title={t('plug.bundledTitle')} description={t('plug.bundledHint')}
      actions={canManage && installed.length > 0 && notInstalled.length > 0 && <Button type="button" variant="secondary" disabled={busy !== null}
        onClick={installAll}>
        <PackageCheck size={16} aria-hidden="true" />{busy === 'all' ? t('plug.installing') : t('plug.installAllCount', { n: String(notInstalled.length) })}</Button>}>
      {kinds.length > 1 && <SegmentedControl<"all" | PluginKind> className="plugin-filter" label={t('plug.show')} value={kind} onChange={setKind}
        options={[{ value: 'all' as 'all' | PluginKind, label: <>{t('plug.all')} <span className="plugin-filter-count">{catalog.length}</span></> },
          ...kinds.map(entry => ({ value: entry.value, label: <>{KIND_META[entry.value].label} <span className="plugin-filter-count">{entry.count}</span></> }))]} />}
      <div className="plugin-grid">
        {shownCatalog.map(plugin => {
          const current = plugin.installed_version === plugin.version;
          return <article key={plugin.id} className="plugin-card" data-catalog>
            <header>
              <PluginMark review={plugin.review} />
              <div>
                <h3>{plugin.name}</h3>
                <p className="plugin-meta">v{plugin.version}{plugin.author ? ` · ${plugin.author}` : ''}{plugin.license ? ` · ${plugin.license}` : ''}</p>
              </div>
              {plugin.installed_version && <Badge tone={current ? 'success' : 'caution'}>{current ? t('plug.installed') : t('plug.versionInstalled', { version: plugin.installed_version })}</Badge>}
            </header>
            <p className="plugin-description" dir="auto">{plugin.description}</p>
            <ContributionChips review={plugin.review} />
            <Permissions review={plugin.review} />
            <div className="plugin-actions">
              {canManage && !current && <Button type="button" size="sm" variant="secondary" disabled={busy !== null} aria-label={t('plug.actionName', { action: plugin.installed_version ? t('plug.update') : t('plug.installShort'), name: plugin.name })}
                onClick={() => act(plugin.id, () => installBundled(token, plugin.id), t('plug.installedSummary', { name: plugin.name, summary: contributionSummary(plugin.review) }))}>
                <Download size={14} aria-hidden="true" />{busy === plugin.id ? t('plug.installing') : plugin.installed_version ? t('plug.update') : t('plug.installShort')}</Button>}
              <Button type="button" size="sm" variant="quiet" onClick={() => setReviewing({ plugin, installed: current })}>{t('plug.review')}</Button>
            </div>
          </article>;
        })}
      </div>
      {!canManage && listing && <p className="plugin-footnote">{t('plug.adminOnly')}</p>}
    </Section>

    <Section title={t('plug.build')} description={t('plug.buildHint')}>
      <div className="plugin-build">
        <ol className="plugin-steps">
          <li><span className="plugin-step-mark" aria-hidden="true"><Download size={16} /></span><div>
            <h3>{t('plug.step1')}</h3>
            <p>{t('plug.step1Body')}</p>
            <Button type="button" size="sm" variant="primary" onClick={() => saveStarter().catch(e => setError(errorMessage(e)))}><Download size={14} aria-hidden="true" />{t('plug.downloadStarter')}</Button>
          </div></li>
          <li><span className="plugin-step-mark" aria-hidden="true"><FileJson size={16} /></span><div>
            <h3>{t('plug.step2')}</h3>
            <p>{t('plug.step2Before')}<code>$schema</code>{t('plug.step2After')}</p>
          </div></li>
          <li><span className="plugin-step-mark" aria-hidden="true"><Terminal size={16} /></span><div>
            <h3>{t('plug.step3')}</h3>
            <p>{t('plug.step3Body')}</p>
            <div className="plugin-commands"><CommandLine command={`python manage.py plugin new my-plugin`} /><CommandLine command={`python manage.py plugin validate plugins/my-plugin`} /><CommandLine command={`python manage.py plugin test-tool plugins/my-plugin reverse_text '{"text":"hi"}'`} /><CommandLine command={`python manage.py plugin pack plugins/my-plugin`} /></div>
          </div></li>
          <li><span className="plugin-step-mark" aria-hidden="true"><Upload size={16} /></span><div>
            <h3>{t('plug.step4')}</h3>
            <p>{t('plug.step4Body')}</p>
          </div></li>
        </ol>
        <dl className="plugin-limits">
          {listing && <>
            <div><dt>{t('plug.limit.types')}</dt><dd>{t('plug.limit.typesValue')}</dd></div>
            <div><dt>{t('plug.limit.code')}</dt><dd>Python <code>run(args)</code>{t('plug.limit.codeValue', { n: String(listing.limits.handler_bytes) })}</dd></div>
            <div><dt>{t('plug.panels')}</dt><dd>{t('plug.limit.panelsValue')}</dd></div>
            <div><dt>{t('plug.limit.package')}</dt><dd>{t('plug.limit.packageValue', { files: String(listing.limits.files), kb: String(Math.round(listing.limits.zip_bytes / 1024)) })}</dd></div>
          </>}
        </dl>
      </div>
    </Section>

    {reviewing && <ReviewDialog token={token} plugin={reviewing.plugin} installed={reviewing.installed} canManage={canManage}
      codeExecution={!!listing?.code_execution} onClose={() => setReviewing(null)}
      onInstall={() => { const plugin = reviewing.plugin; setReviewing(null); void act(plugin.id, () => installBundled(token, plugin.id), t('plug.installedFile', { name: plugin.name })); }} />}

    <Dialog open={confirmRemove !== null} title={t('plug.uninstallTitle', { name: confirmRemove?.name ?? '' })} onClose={() => setConfirmRemove(null)}
      description={t('plug.uninstallHint')}
      footer={<Button variant="primary" type="button" onClick={() => {
        const plugin = confirmRemove; setConfirmRemove(null);
        if (plugin) void act(plugin.id, () => uninstallPlugin(token, plugin.id), t('plug.uninstalled', { name: plugin.name }));
      }}>{t('plug.uninstall')}</Button>}>
      <span />
    </Dialog>
  </div>;
}
