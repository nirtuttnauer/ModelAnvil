import { useEffect, useRef, useState } from 'react';
import { BookOpen, ChartNoAxesColumn, Download, FileJson, FlaskConical, LayoutPanelTop, PackageCheck, ShieldCheck, SlidersHorizontal, Terminal, Upload, Wrench } from 'lucide-react';
import { Badge, Button, Dialog, MultilineControl, Notice, Section, SegmentedControl, Stat, StatRow, StatusBadge } from '../components/ui';
import { EmptyState } from '../components/Feedback';
import { errorMessage } from '../api/client';
import {
  PERMISSION_LABELS, RECIPE_LABELS, contributionSummary, downloadStarter, pluginKind, installAllBundled, installBundled, installUpload, listPlugins, sampleArguments, setPluginEnabled, testPluginTool, uninstallPlugin,
  type CatalogPlugin, type InstalledPlugin, type PluginKind, type PluginListing, type PluginReview,
} from '../api/plugins';
import './plugins.css';

const PLACEMENT_LABELS: Record<string, string> = { overview: 'Overview', evaluation: 'Evaluate', recipes: 'Recipes', training: 'Fine-tune' };

const KIND_META: Record<PluginKind, { label: string; icon: typeof Wrench }> = {
  metrics: { label: 'Metrics', icon: ChartNoAxesColumn },
  tools: { label: 'Tools', icon: Wrench },
  training: { label: 'Training', icon: SlidersHorizontal },
  recipes: { label: 'Recipes and panels', icon: BookOpen },
};
function PluginMark({ review, muted }: { review: PluginReview; muted?: boolean }) {
  const kind = pluginKind(review);
  const Icon = kind === 'recipes' && !review.recipes.length ? LayoutPanelTop : KIND_META[kind].icon;
  return <span className="plugin-mark" data-kind={kind} data-muted={muted || undefined} aria-hidden="true"><Icon size={18} /></span>;
}

function ContributionChips({ review }: { review: PluginReview }) {
  const chips = [
    { icon: Wrench, count: review.tools.length, one: 'tool', many: 'tools' },
    { icon: BookOpen, count: review.recipes.length, one: 'recipe', many: 'recipes' },
    { icon: ChartNoAxesColumn, count: review.metrics.length, one: 'metric', many: 'metrics' },
    { icon: SlidersHorizontal, count: review.training_presets?.length ?? 0, one: 'training preset', many: 'training presets' },
    { icon: LayoutPanelTop, count: review.panels.length, one: 'panel', many: 'panels' },
  ].filter(chip => chip.count);
  return <ul className="plugin-chips" aria-label="Adds">
    {chips.map(({ icon: Icon, count, one, many }) => <li key={one}><Icon size={14} aria-hidden="true" />{count} {count === 1 ? one : many}</li>)}
  </ul>;
}

function Permissions({ review }: { review: PluginReview }) {
  if (!review.permissions.length) return <p className="plugin-permissions"><ShieldCheck size={14} aria-hidden="true" />Data only. Nothing runs.</p>;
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
    } catch (e) { setResult({ ok: false, text: e instanceof SyntaxError ? 'Arguments must be valid JSON.' : errorMessage(e) }); }
    finally { setBusy(false); }
  }
  return <div className="plugin-tester">
    <MultilineControl label="Arguments" rows={4} value={text} onChange={e => setText(e.target.value)} spellCheck={false} />
    <div className="plugin-tester-actions">
      <Button type="button" size="sm" disabled={busy || !codeExecution} onClick={run}><FlaskConical size={14} aria-hidden="true" />{busy ? 'Running in sandbox…' : 'Run in sandbox'}</Button>
      {!codeExecution && <small>Turn on code execution in Workspace settings to run plugin tools.</small>}
    </div>
    {result && <pre className="plugin-tester-result" data-ok={result.ok} aria-live="polite">{result.text}</pre>}
  </div>;
}

function ReviewDialog({ token, plugin, installed, codeExecution, canManage, onClose, onInstall }: {
  token: string; plugin: InstalledPlugin | CatalogPlugin; installed: boolean; codeExecution: boolean; canManage: boolean; onClose(): void; onInstall?(): void;
}) {
  const { review } = plugin;
  return <Dialog open size="lg" title={`${plugin.name} ${plugin.version}`} description={plugin.description} onClose={onClose}
    footer={!installed && canManage && onInstall ? <Button variant="primary" type="button" onClick={onInstall}>Install plugin</Button> : undefined}>
    <div className="plugin-review">
      <Notice tone="info"><strong>What this plugin can do.</strong> <Permissions review={review} /></Notice>
      {review.tools.length > 0 && <section>
        <h3><Wrench size={16} aria-hidden="true" />Tools for chat models</h3>
        <p className="plugin-boundary">{review.tools[0].boundary}</p>
        {review.tools.map(tool => <article key={tool.name} className="plugin-item">
          <header><code>{tool.name}</code></header>
          <p>{tool.description}</p>
          <p className="plugin-args">Arguments: {Object.keys((tool.parameters.properties ?? {}) as object).join(', ') || 'none'}</p>
          {installed && canManage && <ToolTester token={token} plugin={plugin.id} tool={tool.name} parameters={tool.parameters} codeExecution={codeExecution} />}
        </article>)}
      </section>}
      {review.recipes.length > 0 && <section>
        <h3><BookOpen size={16} aria-hidden="true" />Recipe templates</h3>
        <p className="plugin-boundary">{review.recipes[0].boundary}. Open them from Recipes, under From plugins.</p>
        {review.recipes.map(recipe => <article key={recipe.id} className="plugin-item"><header><strong>{recipe.name}</strong></header><p>{recipe.description}</p></article>)}
      </section>}
      {review.metrics.length > 0 && <section>
        <h3><ChartNoAxesColumn size={16} aria-hidden="true" />Evaluation metrics</h3>
        <p className="plugin-boundary">{review.metrics[0].boundary}. Suites store a frozen copy, so scores never change when the plugin does.</p>
        {review.metrics.map(metric => <article key={metric.id} className="plugin-item">
          <header><strong>{metric.name}</strong><Badge tone="neutral">{metric.kind.replaceAll('_', ' ')}</Badge></header>
          <p>{metric.description}</p>
        </article>)}
      </section>}
      {review.training_presets?.length > 0 && <section>
        <h3><SlidersHorizontal size={16} aria-hidden="true" />Training presets</h3>
        <p className="plugin-boundary">{review.training_presets[0].boundary}. Pick them in Fine-tune, under Advanced settings.</p>
        {review.training_presets.map(preset => <article key={preset.id} className="plugin-item">
          <header><strong>{preset.name}</strong>{preset.model_size && <Badge tone="neutral">{preset.model_size}</Badge>}</header>
          <p>{preset.description}</p>
          <p className="plugin-args">{RECIPE_LABELS[preset.recipe] ?? preset.recipe} · {preset.steps} steps{preset.learning_rate !== undefined ? ` · learning rate ${preset.learning_rate}` : ''}{preset.validation_interval !== undefined ? ` · validate every ${preset.validation_interval}` : ''}</p>
          {preset.notes && <p className="plugin-args">{preset.notes}</p>}
        </article>)}
      </section>}
      {review.panels.length > 0 && <section>
        <h3><LayoutPanelTop size={16} aria-hidden="true" />Panels</h3>
        <p className="plugin-boundary">{review.panels[0].boundary}.</p>
        {review.panels.map(panel => <article key={panel.id} className="plugin-item"><header><strong>{panel.title}</strong><Badge tone="neutral">On {PLACEMENT_LABELS[panel.placement]}</Badge></header></article>)}
      </section>}
      <p className="plugin-digest">Content digest <code>{plugin.digest.slice(0, 16)}…</code>. Runs pin this digest and stop if the plugin changes.</p>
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
  const installAll = () => act('all', () => installAllBundled(token), `Installed all ${catalog.length} bundled plugins.`);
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
      <Stat label="Installed" value={installed.length} hint={`${enabled.length} enabled`} />
      <Stat label="Tools" value={count('tools')} hint="Offered next to MCP" />
      <Stat label="Metrics" value={count('metrics')} hint="For evaluation suites" />
      <Stat label="Training presets" value={count('training_presets')} hint="For SLM and LLM fine-tunes" />
      <Stat label="Recipes and panels" value={count('recipes') + count('panels')} hint={`${count('recipes')} ${count('recipes') === 1 ? 'recipe' : 'recipes'} · ${count('panels')} ${count('panels') === 1 ? 'panel' : 'panels'}`} />
    </StatRow>}

    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    {needsCode && <Notice tone="caution">Plugin tools stay unavailable in chat until a project admin turns on code execution in Workspace settings. They then run in the same offline sandbox as the Python tool, after your approval.</Notice>}

    <Section title="Installed" description="Plugins add tools, recipes, metrics and panels to this project. Turning one off hides everything it adds."
      actions={canManage && <>
        <input ref={upload} type="file" accept=".zip,application/zip" hidden onChange={e => {
          const file = e.target.files?.[0]; e.target.value = '';
          if (file) void act('upload', () => installUpload(token, file), `Installed ${file.name}.`);
        }} />
        <Button type="button" disabled={busy !== null} onClick={() => upload.current?.click()}><Upload size={16} aria-hidden="true" />{busy === 'upload' ? 'Checking…' : 'Upload .zip'}</Button>
      </>}>
      {listing && !installed.length && <EmptyState title="No plugins yet" description="Install a bundled plugin below, or upload a .zip with a modelanvil-plugin.json manifest."
        action={canManage && notInstalled.length > 0 ? <Button type="button" size="sm" variant="primary" disabled={busy !== null} onClick={installAll}><PackageCheck size={14} aria-hidden="true" />{busy === 'all' ? 'Installing…' : `Install all ${notInstalled.length} bundled`}</Button> : undefined} />}
      {installed.length > 0 && <div className="plugin-grid">
        {installed.map(plugin => <article key={plugin.id} className="plugin-card" data-enabled={plugin.enabled}>
          <header>
            <PluginMark review={plugin.review} muted={!plugin.enabled} />
            <div>
              <h3>{plugin.name}</h3>
              <p className="plugin-meta">v{plugin.version} · {plugin.source === 'upload' ? 'Uploaded' : 'Bundled'}{plugin.author ? ` · ${plugin.author}` : ''}</p>
            </div>
            <StatusBadge status={plugin.enabled ? 'enabled' : 'disabled'} tone={plugin.enabled ? 'success' : 'neutral'} label={plugin.enabled ? 'On' : 'Off'} />
          </header>
          <p className="plugin-description">{plugin.description}</p>
          <ContributionChips review={plugin.review} />
          <Permissions review={plugin.review} />
          <div className="plugin-actions">
            {canManage && <Button type="button" size="sm" variant="secondary" disabled={busy !== null}
              onClick={() => act(plugin.id, () => setPluginEnabled(token, plugin.id, !plugin.enabled), `${plugin.name} is ${plugin.enabled ? 'off' : 'on'}.`)}>
              {plugin.enabled ? 'Turn off' : 'Turn on'}</Button>}
            <Button type="button" size="sm" variant="quiet" onClick={() => setReviewing({ plugin, installed: true })}>Review</Button>
            {canManage && <Button type="button" size="sm" variant="quiet" className="plugin-remove" disabled={busy !== null} onClick={() => setConfirmRemove(plugin)}>Uninstall</Button>}
          </div>
        </article>)}
      </div>}
    </Section>

    <Section title="Bundled plugins" description="Ready-made plugins that ship with ModelAnvil: data hygiene, metrics, tools, training presets and planners."
      actions={canManage && installed.length > 0 && notInstalled.length > 0 && <Button type="button" variant="secondary" disabled={busy !== null}
        onClick={installAll}>
        <PackageCheck size={16} aria-hidden="true" />{busy === 'all' ? 'Installing…' : `Install all (${notInstalled.length})`}</Button>}>
      {kinds.length > 1 && <SegmentedControl<"all" | PluginKind> className="plugin-filter" label="Show bundled plugins" value={kind} onChange={setKind}
        options={[{ value: 'all' as 'all' | PluginKind, label: <>All <span className="plugin-filter-count">{catalog.length}</span></> },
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
              {plugin.installed_version && <Badge tone={current ? 'success' : 'caution'}>{current ? 'Installed' : `v${plugin.installed_version} installed`}</Badge>}
            </header>
            <p className="plugin-description">{plugin.description}</p>
            <ContributionChips review={plugin.review} />
            <Permissions review={plugin.review} />
            <div className="plugin-actions">
              {canManage && !current && <Button type="button" size="sm" variant="secondary" disabled={busy !== null} aria-label={`${plugin.installed_version ? 'Update' : 'Install'} ${plugin.name}`}
                onClick={() => act(plugin.id, () => installBundled(token, plugin.id), `Installed ${plugin.name}: ${contributionSummary(plugin.review)}.`)}>
                <Download size={14} aria-hidden="true" />{busy === plugin.id ? 'Installing…' : plugin.installed_version ? 'Update' : 'Install'}</Button>}
              <Button type="button" size="sm" variant="quiet" onClick={() => setReviewing({ plugin, installed: current })}>Review</Button>
            </div>
          </article>;
        })}
      </div>
      {!canManage && listing && <p className="plugin-footnote">Only project admins can install, turn off or remove plugins.</p>}
    </Section>

    <Section title="Build your own" description="A plugin is a folder with a modelanvil-plugin.json manifest. Start from the starter, check it, then upload the .zip above.">
      <div className="plugin-build">
        <ol className="plugin-steps">
          <li><span className="plugin-step-mark" aria-hidden="true"><Download size={16} /></span><div>
            <h3>Get the starter</h3>
            <p>One example of every contribution type: a tool, a recipe, a metric, a training preset and a panel.</p>
            <Button type="button" size="sm" variant="primary" onClick={() => saveStarter().catch(e => setError(errorMessage(e)))}><Download size={14} aria-hidden="true" />Download starter .zip</Button>
          </div></li>
          <li><span className="plugin-step-mark" aria-hidden="true"><FileJson size={16} /></span><div>
            <h3>Edit the manifest</h3>
            <p>Keep the <code>$schema</code> line and your editor completes fields and flags mistakes as you type. Delete what you don't need; permissions must match what is left.</p>
          </div></li>
          <li><span className="plugin-step-mark" aria-hidden="true"><Terminal size={16} /></span><div>
            <h3>Check and pack</h3>
            <p>From a ModelAnvil checkout:</p>
            <pre className="plugin-commands"><code>{`python manage.py plugin new my-plugin
python manage.py plugin validate plugins/my-plugin
python manage.py plugin test-tool plugins/my-plugin reverse_text '{"text":"hi"}'
python manage.py plugin pack plugins/my-plugin`}</code></pre>
          </div></li>
          <li><span className="plugin-step-mark" aria-hidden="true"><Upload size={16} /></span><div>
            <h3>Upload and review</h3>
            <p>Upload the .zip under Installed. ModelAnvil validates it again, shows what it can do and pins its digest.</p>
          </div></li>
        </ol>
        <dl className="plugin-limits">
          {listing && <>
            <div><dt>Contribution types</dt><dd>Tools, recipes, metrics, training presets, panels</dd></div>
            <div><dt>Tool code</dt><dd>Python <code>run(args)</code>, {listing.limits.handler_bytes} bytes, offline sandbox</dd></div>
            <div><dt>Panels</dt><dd>Self-contained HTML, no network</dd></div>
            <div><dt>Package</dt><dd>{listing.limits.files} files, {Math.round(listing.limits.zip_bytes / 1024)} KB .zip</dd></div>
          </>}
        </dl>
      </div>
    </Section>

    {reviewing && <ReviewDialog token={token} plugin={reviewing.plugin} installed={reviewing.installed} canManage={canManage}
      codeExecution={!!listing?.code_execution} onClose={() => setReviewing(null)}
      onInstall={() => { const plugin = reviewing.plugin; setReviewing(null); void act(plugin.id, () => installBundled(token, plugin.id), `Installed ${plugin.name}.`); }} />}

    <Dialog open={confirmRemove !== null} title={`Uninstall ${confirmRemove?.name ?? ''}?`} onClose={() => setConfirmRemove(null)}
      description="Its tools, recipes and panels disappear from this project. Evaluation suites keep their frozen copies of its metrics."
      footer={<Button variant="primary" type="button" onClick={() => {
        const plugin = confirmRemove; setConfirmRemove(null);
        if (plugin) void act(plugin.id, () => uninstallPlugin(token, plugin.id), `Uninstalled ${plugin.name}.`);
      }}>Uninstall</Button>}>
      <span />
    </Dialog>
  </div>;
}
