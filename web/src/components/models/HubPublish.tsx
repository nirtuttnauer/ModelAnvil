import { useEffect, useState } from 'react';
import { CheckCircle2, ExternalLink, Lock, UploadCloud } from 'lucide-react';
import { Button, Checkbox, LinkButton, TextControl } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { blockerLink, publishPath, repoProblem, type HubPublishReceipt, type HubPublishStatus } from '../../api/hub-publish';

/** Publish the finished model's files and a model card to the connected Hugging Face account. */
export function HubPublish({ runId, token }: { runId: string; token: string }) {
  const [status, setStatus] = useState<HubPublishStatus | null>(null);
  const [repo, setRepo] = useState('');
  const [isPrivate, setPrivate] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [receipt, setReceipt] = useState<HubPublishReceipt | null>(null);
  useEffect(() => {
    if (!token.trim()) return;
    const controller = new AbortController();
    apiRequest<HubPublishStatus>(publishPath(runId), token, { signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) { setStatus(value); setRepo(value.suggested_repo || ''); } })
      .catch(() => undefined);
    return () => controller.abort();
  }, [runId, token]);
  if (!status) return null;
  const problem = repo ? repoProblem(repo, status.owners) : '';
  async function publish() {
    if (repoProblem(repo, status!.owners)) return;
    setBusy(true); setError(''); setReceipt(null);
    try {
      setReceipt(await apiRequest<HubPublishReceipt>(publishPath(runId), token, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ repo_id: repo.trim(), private: isPrivate }) }));
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  const blocker = status.reasons[0];
  const link = blocker ? blockerLink(blocker) : null;
  return <div className="hub-publish">
    <div className="hub-publish-head"><UploadCloud size={18} aria-hidden="true" /><div><h3>Publish to Hugging Face</h3>
      <p>Uploads the model files, tokenizer, licence and a generated model card, so anyone you share it with can load it with Transformers.</p></div></div>
    {!status.can_publish ? <p className="hub-publish-blocked">{blocker}{link && <> <a href={link.href}>{link.label}</a></>}</p> : <>
      <form className="hub-publish-form" onSubmit={event => { event.preventDefault(); void publish(); }}>
        <TextControl label="Repository" value={repo} maxLength={200} spellCheck={false} autoComplete="off" onChange={event => setRepo(event.target.value)}
          hint={status.owners.length > 1 ? `Your account or ${status.owners.slice(1).join(', ')}` : undefined} error={problem || undefined} />
        <Checkbox label={<span className="hub-publish-private"><Lock size={13} aria-hidden="true" />Private repository</span>} checked={isPrivate || !status.public_allowed}
          disabled={!status.public_allowed} onChange={event => setPrivate(event.target.checked)} />
        <Button type="submit" variant="primary" disabled={busy || !!problem || !repo}><UploadCloud size={15} aria-hidden="true" />{busy ? 'Publishing…' : 'Publish'}</Button>
      </form>
      {!status.public_allowed && <p className="muted hub-publish-note">Repositories are created private. Make one public on Hugging Face when you’re ready.</p>}
    </>}
    {error && <p className="error-text" role="alert">{error}</p>}
    {receipt && <p className="hub-publish-done" role="status"><CheckCircle2 size={15} aria-hidden="true" />{receipt.created ? 'Created' : 'Updated'} <strong>{receipt.repo_id}</strong> with {receipt.files.length} files at commit <code>{receipt.revision.slice(0, 7)}</code>
      <LinkButton size="sm" variant="quiet" href={receipt.url} target="_blank" rel="noreferrer">Open<ExternalLink size={13} aria-hidden="true" /></LinkButton></p>}
    {!receipt && status.publications.length > 0 && <ul className="hub-publish-history" aria-label="Earlier publications">
      {status.publications.slice().reverse().map(item => <li key={item.revision}><a href={`https://huggingface.co/${item.repo_id}`} target="_blank" rel="noreferrer">{item.repo_id}</a> · <code>{item.revision.slice(0, 7)}</code>{item.private ? ' · private' : ''}</li>)}
    </ul>}
  </div>;
}
