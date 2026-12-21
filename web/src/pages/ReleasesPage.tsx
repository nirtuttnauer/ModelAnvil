import { Badge, Button, Dialog, Disclosure, KeyValueList, Notice, RecordTable, Section, Select, StatusBadge, TextControl, When } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { Identifier } from '../components/shared/Identifier';
import { runHash } from '../api/runs';
import { ReleaseGateChecklist } from '../components/releases/ReleaseGateChecklist';
import { InspectorPanel } from '../components/shared/InspectorPanel';
import { DataInspector } from '../components/shared/DataInspector';
import React from 'react';
import { apiPage, apiRequest, errorMessage, apiDownload } from '../api/client';
import { CandidateReview } from '../components/releases/CandidateReview';
import { ResourceState } from '../components/shared/ResourceState';
import { statusLabel } from '../api/status';
import { ChartPanel, ChartEmpty, SegmentBar } from '../components/shared/Charts';
import './styles/operations.css';
import { EvidenceLabel } from '../components/shared/EvidenceLabel';
import { t, tp } from '../i18n';

interface ReleaseVersion {
  release_version_id: string; revision_no: number; release: number; status: string; recorded_status?: string;
  candidate_type?: string; candidate_ref?: string; model_version?: number | null; manifest_digest?: string; created_at?: string;
  local_review?: { state: string; criteria: { key: string; required: unknown; actual: unknown; passed: boolean }[]; evaluation_run: string; production_qualified: boolean }; execution_evidence?: unknown; gate_results?: unknown; model_card?: unknown;
}
interface ServingEndpoint {
  endpoint_id: string; endpoint_key: string; name: string; created_at?: string; updated_at?: string;
  deployments?: unknown[]; active_deployment: { deployment_id: string; release_version: number; release_version_id: string; revision_no: number; readiness_state: string; recorded_readiness_state?: string; execution_evidence?: unknown } | null;
}

interface ReleasesPageProps {
  token?: string;
  refreshKey?: number;
}

export function ReleasesPage({ token, refreshKey = 0 }: ReleasesPageProps) {
  const endpointFormId = React.useId();
  const [endpoints, setEndpoints] = React.useState<ServingEndpoint[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [showModal, setShowModal] = React.useState(false);
  const [reviewOpen, setReviewOpen] = React.useState(false);
  const [newKey, setNewKey] = React.useState('');
  const [newName, setNewName] = React.useState('');
  const [submitting, setSubmitting] = React.useState(false);
  const [notice, setNotice] = React.useState<string | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [releaseVersions, setReleaseVersions] = React.useState<ReleaseVersion[]>([]);
  const [releaseVersion, setReleaseVersion] = React.useState(() => new URLSearchParams(window.location.hash.split('?')[1]).get('release_version') || '');
  const [sbomBusy, setSbomBusy] = React.useState(false);
  const [sbomJson, setSbomJson] = React.useState<string | null>(null);
  const [sbomEvidence, setSbomEvidence] = React.useState<{ verified?: boolean; warnings?: string[] } | null>(null);

  const fetchEndpoints = React.useCallback(async () => {
    if (!token?.trim()) {
      setLoading(false);
      setEndpoints([]); setReleaseVersions([]); setReleaseVersion(''); setSbomJson(null);
      return;
    }
    setLoading(true); setError(null);
    try {
      const [page, versions] = await Promise.all([apiPage<ServingEndpoint>('/api/v1/serving-endpoints/', token), apiPage<ReleaseVersion>('/api/v1/release-versions/', token)]);
      setEndpoints(page.results); setReleaseVersions(versions.results);
    } catch (err) { setEndpoints([]); setReleaseVersions([]); setError(errorMessage(err)); }
    finally { setLoading(false); }

  }, [token, refreshKey]);

  React.useEffect(() => { setSbomJson(null); setNotice(null); }, [token]);

  React.useEffect(() => {
    fetchEndpoints();
  }, [fetchEndpoints, refreshKey]);

  async function handleCreateEndpoint(e: React.FormEvent) {
    e.preventDefault();
    if (!token?.trim() || !newKey.trim()) return;
    setSubmitting(true); setError(null);
    try {
      await apiRequest('/api/v1/serving-endpoints/', token, { method: 'POST',
        body: JSON.stringify({ endpoint_key: newKey.trim(), name: newName.trim() || newKey.trim() }) });
      setShowModal(false); setNewKey(''); setNewName('');
      setNotice(t('rel.endpointCreated', { key: newKey }));
      await fetchEndpoints();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  async function handleGenerateSbom(saveArtifact = false) {
    if (!releaseVersion) return;
    setSbomBusy(true); setError(null);
    try {
      const report = await apiRequest<{spdx_document: unknown; verified?: boolean; warnings?: string[]; sbom_artifact?: {artifact_id: string}}>(`/api/v1/release-versions/${releaseVersion}/sbom/`, token || '', saveArtifact ? {method: 'POST', body: '{}'} : {});
      setSbomJson(JSON.stringify(report.spdx_document, null, 2));
      setSbomEvidence(report);
      if (report.sbom_artifact) setNotice(t('rel.sbomSaved', { id: report.sbom_artifact.artifact_id }));
    } catch (err) { setError(errorMessage(err)); } finally { setSbomBusy(false); }
  }
  function downloadSbom() {
    if (!sbomJson) return;
    const url = URL.createObjectURL(new Blob([sbomJson], {type: 'application/json'}));
    const link = document.createElement('a'); link.href = url; link.download = `release-${releaseVersion}.spdx.json`; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function downloadReleaseBundle() {
    if (!releaseVersion) return;
    setSbomBusy(true); setError(null);
    try {
      if (selected?.local_review) {
        const archive = await apiDownload(`/api/v1/release-versions/${releaseVersion}/download/`, token || '');
        const url = URL.createObjectURL(archive); const link = document.createElement('a');
        link.href = url; link.download = `candidate-${releaseVersion}.zip`; link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        setNotice(t('rel.downloadedReviewed')); return;
      }
      const bundle = await apiRequest<{model_bundle?: unknown}>(`/api/v1/release-versions/${releaseVersion}/export-bundle/`, token || '');
      const url = URL.createObjectURL(new Blob([JSON.stringify(bundle, null, 2)], {type: 'application/json'}));
      const link = document.createElement('a'); link.href = url; link.download = `release-${releaseVersion}.bundle.json`; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setNotice(bundle.model_bundle ? t('rel.downloadedBundle') : t('rel.downloadedMetadata'));
    } catch (err) { setError(errorMessage(err)); } finally { setSbomBusy(false); }
  }

  async function servingAction(endpoint: ServingEndpoint, action: 'deploy-local' | 'rollback' | 'local-health' | 'completions') {
    setSubmitting(true); setError(null);
    try {
      const result = await apiRequest<{ state?: string; readiness_state?: string; text?: string; production_qualified?: boolean }>(`/api/v1/serving-endpoints/${endpoint.endpoint_id}/${action}/`, token || '',
        action === 'local-health' ? {} : { method: 'POST', body: JSON.stringify(action === 'deploy-local' ? { release_version_id: releaseVersion } : action === 'completions' ? { prompt: 'x', max_tokens: 2 } : {}) });
      setNotice(t('rel.actionResult', { name: endpoint.name, action, state: statusLabel(result.state || result.readiness_state || 'completed'), output: result.text !== undefined ? ` · ${t('rel.output', { text: result.text })}` : '' }));
      await fetchEndpoints();
    } catch(e) { await fetchEndpoints(); setError(errorMessage(e)); } finally { setSubmitting(false); }
  }
  const selected = releaseVersions.find(v => v.release_version_id === releaseVersion);
  const states = [...new Set(releaseVersions.map(v => v.status))].map(label => ({ label: statusLabel(label), value: releaseVersions.filter(v => v.status === label).length }));
  const linkedEndpoints = selected ? endpoints.filter(ep => ep.active_deployment?.release_version_id === selected.release_version_id) : [];
  const ready = !!token?.trim();
  const sbomDisabled = !releaseVersion || sbomBusy || !ready;
  function choose(id: string) { setReleaseVersion(id); setSbomJson(null); }

  return <div className="ops-page">
    <Section title={t('rel.versions')} description={t('rel.versionsHint')} actions={<>
      <Select aria-label={t('rel.versionForSbom')} value={releaseVersion} onChange={e => choose(e.target.value)}>
        <option value="">{t('rel.selectVersion')}</option>{releaseVersions.map(v => <option key={v.release_version_id} value={v.release_version_id}>{t('rel.releaseR', { revision: String(v.revision_no) })} · {statusLabel(v.status)}</option>)}
      </Select>
      <Button type="button" variant="primary" disabled={!ready || submitting} onClick={() => setReviewOpen(true)}>{t('rel.newCandidate')}</Button>
      <Button type="button" disabled={!ready || submitting} onClick={() => setShowModal(true)}>{t('rel.newEndpoint')}</Button>
    </>}>
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      <ResourceState loading={loading && !releaseVersions.length} error={error} onRetry={() => void fetchEndpoints()} />
      <div data-ui="split" data-open={selected ? '' : undefined}>
        <div className="ops-main">
          {!loading && !error && !releaseVersions.length && <EmptyState kind="releases" title={t('rel.empty')} description={ready ? t('rel.emptyHint') : t('rel.connect')} />}
          {!!releaseVersions.length && <div className="table-scroll" tabIndex={0}><RecordTable>
            <thead><tr><th>{t('rel.col.version')}</th><th>{t('eval.col.candidate')}</th><th>{t('eval.col.state')}</th><th>{t('eval.createdAt')}</th></tr></thead>
            <tbody>{releaseVersions.map(v => <tr key={v.release_version_id} aria-selected={selected === v || undefined}>
              <td><Button type="button" variant="quiet" size="sm" onClick={() => choose(v.release_version_id)}>{t('rel.releaseR', { revision: String(v.revision_no) })}</Button></td>
              <td>{v.candidate_type || t('common.notReported')}</td>
              <td><StatusBadge status={v.status} />{v.recorded_status && v.recorded_status !== v.status && <small>{t('rel.recordedState', { state: statusLabel(v.recorded_status) })}</small>}</td>
              <td>{v.created_at ? <When value={v.created_at} /> : t('common.notReported')}</td>
            </tr>)}</tbody>
          </RecordTable></div>}
        </div>
        {selected && <InspectorPanel key={selected.release_version_id} eyebrow={t('rel.release')} title={t('rel.releaseR', { revision: String(selected.revision_no) })} closeLabel={t('rel.closeDetails')} onClose={() => choose('')}>
          <div data-ui="actions"><StatusBadge status={selected.status} /></div>
          <KeyValueList items={[
            { label: t('rel.reportedState'), value: statusLabel(selected.status) },
            { label: t('rel.recordedStateLabel'), value: statusLabel(selected.recorded_status || selected.status) },
            { label: t('rel.candidateType'), value: selected.candidate_type || t('common.notReported') },
            { label: t('rel.candidateRef'), value: selected.candidate_ref ? <Identifier value={selected.candidate_ref} label={t('rel.candidateRef')} display="code" /> : t('common.notReported') },
            { label: t('rel.modelVersion'), value: selected.model_version ? <Identifier value={selected.model_version} label={t('rel.modelVersionId')} display="code" /> : t('rel.notLinked') },
            { label: t('rel.linkedEndpoints'), value: t('rel.inLoadedPage', { count: String(linkedEndpoints.length) }) },
            { label: t('rel.manifest'), value: selected.manifest_digest ? <Identifier value={selected.manifest_digest} label="Manifest SHA-256" display="code" /> : t('common.notReported') },
            { label: t('rel.versionId'), value: <Identifier value={selected.release_version_id} label={t('rel.versionId')} display="code" /> },
          ]} />
          {selected.local_review && <ReleaseGateChecklist criteria={selected.local_review.criteria} state={selected.local_review.state} evidenceHref={runHash('evaluation', selected.local_review.evaluation_run)} />}
          <div data-ui="actions">
            <Button type="button" size="sm" disabled={sbomDisabled} onClick={() => void handleGenerateSbom()}>{sbomBusy ? t('rel.loading') : t('rel.viewSbom')}</Button>
            <Button type="button" size="sm" disabled={sbomDisabled} onClick={() => void handleGenerateSbom(true)}>{t('rel.saveSbom')}</Button>
            <Button type="button" size="sm" disabled={sbomDisabled} onClick={downloadReleaseBundle}>{t('rel.downloadBundle')}</Button>
          </div>
          <EvidenceLabel evidence={selected.execution_evidence as { level?: string; source?: string; production_qualified?: boolean } | undefined} />
          <Disclosure summary={t('rel.executionEvidence')} variant="quiet" open>{selected.execution_evidence ? <DataInspector value={selected.execution_evidence} /> : <p className="muted">{t('rel.noEvidence')}</p>}</Disclosure>
          <Disclosure summary={t('rel.gateResults')} variant="quiet"><DataInspector value={selected.gate_results ?? []} /></Disclosure>
          <Disclosure summary={t('models.card.title')} variant="quiet"><DataInspector value={selected.model_card ?? {}} /></Disclosure>
          <p className="ops-footnote">{t('rel.footnote')}</p>
        </InspectorPanel>}
      </div>
    </Section>
    {sbomJson && <Section title={t('rel.sbom')} description={t('rel.sbomHint')} actions={<><Button type="button" onClick={downloadSbom}>{t('rel.downloadJson')}</Button><Button type="button" variant="quiet" onClick={() => setSbomJson(null)}>{t('rel.close')}</Button></>}>
      <p className="muted">{sbomEvidence?.verified ? t('rel.sbomVerified') : t('rel.sbomUnverified')}</p>
      {sbomEvidence?.warnings?.map(warning => <p className="muted" key={warning}>{warning}</p>)}
      <DataInspector value={JSON.parse(sbomJson)} title={t('rel.inventory')} />
    </Section>}
    <Section title={t('rel.endpoints')} description={t('rel.endpointsHint')}>
      {endpoints.length ? <div className="ops-endpoints">{endpoints.map(ep => <article key={ep.endpoint_id} className="ops-endpoint">
        <div data-ui="actions"><h3>{ep.name || ep.endpoint_key}</h3><Badge tone={ep.active_deployment ? 'success' : 'neutral'}>{ep.active_deployment ? t('rel.pointer') : t('rel.noPointer')}</Badge></div>
        <KeyValueList items={[
          { label: t('rel.deploymentRevision'), value: ep.active_deployment ? t('rel.rev', { revision: String(ep.active_deployment.revision_no) }) : t('common.none') },
          { label: t('rel.readiness'), value: ep.active_deployment?.readiness_state ? statusLabel(ep.active_deployment.readiness_state) : t('common.notReported') },
          ...(ep.active_deployment?.recorded_readiness_state && ep.active_deployment.recorded_readiness_state !== ep.active_deployment.readiness_state ? [{ label: t('rel.recordedReadiness'), value: statusLabel(ep.active_deployment.recorded_readiness_state) }] : []),
          { label: t('run.updated'), value: ep.updated_at ? new Date(ep.updated_at).toLocaleString() : t('common.notReported') },
          { label: t('rel.endpointId'), value: <Identifier value={ep.endpoint_id} label={t('rel.endpointId')} display="code" /> },
        ]} />
        <div data-ui="actions">
          <Button type="button" size="sm" disabled={submitting || !selected?.local_review || selected.local_review.state !== 'approved'} onClick={() => void servingAction(ep, 'deploy-local')}>{t('rel.deploy')}</Button>
          <Button type="button" size="sm" disabled={submitting || !ep.active_deployment} onClick={() => void servingAction(ep, 'local-health')}>{t('rel.health')}</Button>
          <Button type="button" size="sm" disabled={submitting || !ep.active_deployment} onClick={() => void servingAction(ep, 'completions')}>{t('rel.testInference')}</Button>
          <Button type="button" size="sm" disabled={submitting || !ep.active_deployment} onClick={() => void servingAction(ep, 'rollback')}>{t('rel.rollback')}</Button>
        </div>
        {ep.deployments && <Disclosure summary={t('rel.history')} variant="quiet"><DataInspector value={ep.deployments} /></Disclosure>}
        {ep.active_deployment && <Disclosure summary={t('rel.linked')} variant="quiet"><DataInspector value={ep.active_deployment} /></Disclosure>}
      </article>)}</div> : !loading && !error && <EmptyState kind="endpoints" title={t('rel.noEndpoints')} description={t('rel.noEndpointsHint')} />}
    </Section>
    <Disclosure summary={t('eval.insights')} variant="card"><div className="ops-charts">
      <ChartPanel title={t('rel.states')} description={tp('rel.statesHint', releaseVersions.length)}>{releaseVersions.length ? <SegmentBar data={states} unit={t('rel.versionsUnit')} /> : <ChartEmpty message={t('rel.statesEmpty')} />}</ChartPanel>
      <ChartPanel title={t('rel.references')} description={selected ? t('rel.revision', { revision: String(selected.revision_no) }) : t('rel.referencesHint')}>
        {selected ? <KeyValueList items={[
          { label: selected.candidate_type || t('eval.col.candidate'), value: selected.candidate_ref ? <Identifier value={selected.candidate_ref} label={t('rel.candidateRef')} display="code" /> : t('rel.refUnreported') },
          { label: t('rel.release'), value: <Identifier value={selected.release_version_id} label={t('rel.versionId')} display="code" /> },
          { label: t('rel.revisionLabel'), value: `${selected.revision_no} · ${statusLabel(selected.status)}` },
        ]} /> : <ChartEmpty message={t('rel.chooseAbove')} />}
      </ChartPanel>
    </div></Disclosure>
    <CandidateReview token={token || ''} open={reviewOpen} onOpen={() => setReviewOpen(true)} onClose={() => setReviewOpen(false)} onCreated={id => { choose(id); setNotice(t('rel.reviewFrozen')); void fetchEndpoints(); }} />
    <Dialog title={t('rel.newEndpointTitle')} description={t('rel.newEndpointHint')} open={showModal} onClose={() => setShowModal(false)}
      footer={<><Button type="button" disabled={submitting} onClick={() => setShowModal(false)}>{t('common.cancel')}</Button><Button form={endpointFormId} type="submit" variant="primary" disabled={submitting || !ready || !newKey.trim()}>{submitting ? t('rel.creating') : t('rel.createEndpoint')}</Button></>}>
      <form id={endpointFormId} data-ui="form" onSubmit={handleCreateEndpoint}>
        <div data-ui="field-grid">
          <TextControl label={t('rel.endpointKey')} placeholder="svg-generation-primary" value={newKey} onChange={e => setNewKey(e.target.value)} required />
          <TextControl label={t('rel.displayName')} placeholder="SVG generation primary" value={newName} onChange={e => setNewName(e.target.value)} />
        </div>
      </form>
    </Dialog>
  </div>;
}
