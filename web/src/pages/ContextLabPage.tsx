import { Button, Dialog, Disclosure, KeyValueList, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { ContextBlockEditor, ContextBlockInputs } from '../components/context/ContextBlockEditor';
import { objectInput } from '../components/shared/form-data';
import { TextContent } from '../components/shared/DataInspector';
import { Identifier } from '../components/shared/Identifier';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { useEffect, useId, useRef, useState } from 'react';
import { apiPage, apiRequest, errorMessage } from '../api/client';
import { ResourceState } from '../components/shared/ResourceState';
import { ChartEmpty, ChartPanel, SegmentBar } from '../components/shared/Charts';
import './styles/ml-pages.css';
import { ContextExperiments } from '../components/context/ContextExperiments';
import { ContextRecipeAuthor, type ContextModel, type RecipeVersion } from '../components/context/ContextRecipeAuthor';
import { t } from '../i18n';

type Version = RecipeVersion;
interface Compiled { serialized_prompt: string; token_count: number; included_blocks: string[]; dropped_blocks: string[]; budget_exhausted: boolean; block_token_counts?: { block_key: string; token_count: number; truncated: boolean }[] }

export function ContextLabPage({ token = '', refreshKey = 0 }: { token?: string; refreshKey?: number }) {
  const formId = useId();
  const selectionDraft = useDraft('context-selection', { version: '' });
  const [versions, setVersions] = useState<Version[]>([]); const [version, setVersion] = selectionDraft.field('version');
  const [models, setModels] = useState<ContextModel[]>([]); const [revising, setRevising] = useState(false); const [experimentsOpen, setExperimentsOpen] = useState(false);
  const compilationDraft = useDraft('context-inputs', { variables: '{}' }, version);
  const [variables, setVariables] = compilationDraft.field('variables'); const [result, setResult] = useState<Compiled | null>(null);
  const compilation = useRef<AbortController | null>(null);
  const [loading, setLoading] = useState(true); const [busy, setBusy] = useState(false); const [error, setError] = useState<string | null>(null); const [retry, setRetry] = useState(0);
  useEffect(() => { const c = new AbortController(); compilation.current?.abort(); setResult(null); setBusy(false); setLoading(true); setError(null); Promise.all([apiPage<Version>('/api/v1/context-recipe-versions/', token, c.signal), apiPage<ContextModel>('/api/v1/model-versions/', token, c.signal)]).then(([p, m]) => { if (!c.signal.aborted) { setVersions(p.results); setModels(m.results); } }).catch(e => { if (!c.signal.aborted) { setVersions([]); setError(errorMessage(e)); } }).finally(() => { if (!c.signal.aborted) setLoading(false); }); return () => { c.abort(); compilation.current?.abort(); }; }, [token, refreshKey, retry]);
  async function compile(e: React.FormEvent) {
    e.preventDefault(); setError(null); setResult(null);
    let parsed: Record<string, unknown>; try { parsed = objectInput(variables); } catch (e) { setError(errorMessage(e)); return; }
    const request = new AbortController(); compilation.current?.abort(); compilation.current = request; setBusy(true);
    try { const compiled = await apiRequest<Compiled>(`/api/v1/context-recipe-versions/${version}/compile/`, token, { method: 'POST', signal: request.signal, body: JSON.stringify({ variables: parsed }) }); if (!request.signal.aborted) setResult(compiled); }
    catch(e) { if (!request.signal.aborted) setError(errorMessage(e)); } finally { if (!request.signal.aborted) setBusy(false); }
  }
  const draft = useDraft('context-author', { authoring: false as boolean, recipeName: '', modelLimit: '4096', outputReserve: '512', systemText: '', evidenceText: '', questionText: '' });
  const [authoring, setAuthoring] = draft.field('authoring');
  const [recipeName, setRecipeName] = draft.field('recipeName');
  const [modelLimit, setModelLimit] = draft.field('modelLimit');
  const [outputReserve, setOutputReserve] = draft.field('outputReserve');
  const [systemText, setSystemText] = draft.field('systemText');
  const [evidenceText, setEvidenceText] = draft.field('evidenceText');
  const [questionText, setQuestionText] = draft.field('questionText');
  async function saveRecipe(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setError(null);
    try {
      const saved = await apiRequest<{ versions: Version[] }>('/api/v1/context-recipes/', token, { method: 'POST', body: JSON.stringify({ name: recipeName.trim(), initial_version: { model_limit_tokens: Number(modelLimit), output_reserve_tokens: Number(outputReserve), budget_policy: 'trim_lowest_priority', blocks: [
        { block_key: 'system', block_type: 'instruction', role: 'system', priority: 1, order: 0, content_template: systemText },
        { block_key: 'evidence', block_type: 'evidence', role: 'system', priority: 2, order: 1, content_template: evidenceText },
        { block_key: 'question', block_type: 'user_query', role: 'user', priority: 1, order: 2, content_template: questionText },
      ] } }) });
      draft.discard(); setVersion(saved.versions[0].recipe_version_id); setAuthoring(false); setRecipeName(''); setVariables('{}'); setResult(null); setRetry(value => value + 1);
    } catch(e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const selected = versions.find(v => v.recipe_version_id === version);
  const allocation = selected ? (result
    ? [...(result.block_token_counts?.length ? result.block_token_counts.map((block, index) => ({ label: block.block_key, value: block.token_count, color: index % 5 })) : [{ label: t('ctx.estimatedInput'), value: result.token_count, color: 0 }]), { label: t('ctx.outputReserve'), value: selected.output_reserve_tokens, color: 2 }, { label: t('ctx.remaining'), value: Math.max(0, selected.model_limit_tokens - selected.output_reserve_tokens - result.token_count), color: 4 }]
    : [{ label: t('ctx.available'), value: Math.max(0, selected.model_limit_tokens - selected.output_reserve_tokens), color: 0 }, { label: t('ctx.outputReserve'), value: selected.output_reserve_tokens, color: 2 }]) : [];

  return <div className="ml-page">
    <Section title={t('ctx.title')} description={t('ctx.desc')} actions={<>
      <Select aria-label={t('ctx.recipeVersion')} required disabled={busy} value={version} onChange={e => { setVersion(e.target.value); setResult(null); }}>
        <option value="">{t('ctx.selectVersion')}</option>{versions.map((v, index) => <option key={v.recipe_version_id} value={v.recipe_version_id}>{t('ctx.versionOption', { n: String(index + 1), revision: String(v.revision_no), tokens: v.model_limit_tokens.toLocaleString() })}</option>)}
      </Select>
      <Button type="button" variant="primary" disabled={!token.trim() || busy} onClick={() => setAuthoring(true)}>{t('ctx.newRecipe')}</Button>
      {selected && <Button type="button" disabled={busy} onClick={() => setRevising(true)}>{t('ctx.revise')}</Button>}
    </>}>
      <ResourceState loading={loading} error={error} onRetry={() => setRetry(v => v + 1)} />
      {!loading && !error && !versions.length && <EmptyState kind="sources" title={t('ctx.emptyTitle')} description={t('ctx.emptyDesc')} />}
      <form data-ui="form" onSubmit={compile}>
        <DraftIndicator draft={compilationDraft} disabled={busy} />
        {selected && <Disclosure summary={t('ctx.override')} variant="quiet">
          <ContextBlockInputs blocks={selected.blocks.map(block => ({ key: block.block_key, content: block.content_template, role: block.role, essential: block.priority == null ? undefined : block.priority <= 1 }))} value={variables} disabled={busy} onChange={next => { setVariables(next); setResult(null); }} />
        </Disclosure>}
        <div data-ui="actions">
          <Button variant="primary" disabled={busy || !version}>{busy ? t('ctx.compiling') : t('ctx.compile')}</Button>
          <span className="muted">{t('ctx.estimator')}</span>
        </div>
      </form>
      {result && <div className="ml-run">
        <div className="ml-run-head"><h3>{t('ctx.compiled')}</h3><StatusBadge status={result.budget_exhausted ? 'budget_exhausted' : 'compiled'} tone={result.budget_exhausted ? 'caution' : 'success'} label={result.budget_exhausted ? t('ctx.exhausted') : t('ctx.within')} /></div>
        <p role="status" className="muted">{result.budget_exhausted ? t('ctx.exhaustedNote') : t('ctx.withinNote')} {t('ctx.estimatedTokens', { count: result.token_count.toLocaleString() })}</p>
        <TextContent text={result.serialized_prompt} label={t('ctx.exactPrompt')} />
        <KeyValueList columns={2} items={[{ label: t('ctx.included'), value: result.included_blocks.join(', ') || t('ctx.none') }, { label: t('ctx.omitted'), value: result.dropped_blocks.join(', ') || t('ctx.none') }]} />
      </div>}
      <ChartPanel bordered title={result ? t('ctx.allocation') : t('ctx.budget')} description={selected ? t('ctx.limitPolicy', { limit: selected.model_limit_tokens.toLocaleString(), policy: selected.budget_policy }) : t('ctx.selectRecipe')}>
        {selected ? <SegmentBar data={allocation} unit={t('ctx.tokensUnit')} /> : <ChartEmpty message={t('ctx.capacityNote')} />}
      </ChartPanel>
      {selected && <Disclosure summary={t('ctx.savedBlocks')} variant="quiet">
        <p className="muted">{t('ctx.version')} <Identifier value={selected.recipe_version_id} label={t('ctx.versionId')} display="code" /></p>
        <ContextBlockEditor title={t('ctx.savedBlocksV', { revision: String(selected.revision_no) })} blocks={selected.blocks.map(block => ({ key: block.block_key, content: block.content_template, role: block.role,
          essential: block.priority == null ? undefined : block.priority <= 1,
          status: result?.dropped_blocks.includes(block.block_key) ? 'Omitted' : result?.included_blocks.includes(block.block_key) ? 'Included' : 'Saved template',
          tokenCount: result?.block_token_counts?.find(count => count.block_key === block.block_key)?.token_count,
        }))} />
      </Disclosure>}
    </Section>
    {selected && <Disclosure summary={t('ctx.experiments')} variant="card" open={experimentsOpen} onToggle={event => setExperimentsOpen(event.currentTarget.open)}>{experimentsOpen && <ContextExperiments key={`${token}:${selected.recipe_version_id}`} token={token} version={selected} versions={versions} />}</Disclosure>}
    <Dialog title={t('ctx.reviseTitle')} description={t('ctx.reviseDesc')} open={revising} onClose={() => setRevising(false)} size="lg">
      {revising && selected && <ContextRecipeAuthor key={selected.recipe_version_id} token={token} source={selected} versions={versions} models={models} onClose={() => setRevising(false)} onSaved={saved => { setVersion(saved.recipe_version_id); setRevising(false); setResult(null); setRetry(v => v + 1); }} />}
    </Dialog>
    <Dialog title={t('ctx.newRecipe')} description={t('ctx.newDesc')} open={authoring} onClose={() => setAuthoring(false)} size="lg"
      footer={<><Button type="button" disabled={busy} onClick={() => setAuthoring(false)}>{t('common.cancel')}</Button><Button form={formId} type="submit" variant="primary" disabled={busy || !recipeName.trim() || !systemText.trim() || !questionText.trim()}>{t('ctx.save')}</Button></>}>
      <form id={formId} data-ui="form" onSubmit={saveRecipe}>
        <DraftIndicator draft={draft} disabled={busy} />
        <div data-ui="field-grid">
          <div data-span="full"><TextControl label={t('ctx.name')} required maxLength={200} value={recipeName} onChange={event => setRecipeName(event.target.value)} /></div>
          <TextControl label={t('ctx.modelLimit')} type="number" required min={1} max={1000000} value={modelLimit} onChange={event => setModelLimit(event.target.value)} />
          <TextControl label={t('ctx.reserve')} type="number" required min={0} max={Math.max(0, Number(modelLimit) - 1)} value={outputReserve} onChange={event => setOutputReserve(event.target.value)} />
        </div>
        <ContextBlockEditor disabled={busy} title={t('ctx.blocks')} blocks={[
          { key: 'system', label: t('ctx.system'), content: systemText, role: 'system', essential: true },
          { key: 'evidence', label: t('ctx.evidence'), content: evidenceText, role: 'system', essential: false },
          { key: 'question', label: t('ctx.question'), content: questionText, role: 'user', essential: true },
        ]} onChange={(key, content) => { if (key === 'system') setSystemText(content); else if (key === 'evidence') setEvidenceText(content); else setQuestionText(content); }} />
        <p className="muted">{t('ctx.overflowNote')}</p>
      </form>
    </Dialog>
  </div>;
}
