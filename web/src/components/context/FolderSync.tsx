import { useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { folderSyncSummary, type FolderState } from '../../api/folder-sync';
import { Button, Checkbox, Disclosure, KeyValueList, Notice, Select, TextControl } from '../ui';
import { DataInspector } from '../shared/DataInspector';

interface Base { knowledge_base_id: string; name: string }

/** Link a knowledge base to a server folder; changed files are re-indexed on sync. */
export function FolderSync({ token, bases, onIndex }: { token: string; bases: Base[]; onIndex: (indexId: string) => void }) {
  const [baseId, setBaseId] = useState(''), [state, setState] = useState<FolderState | null>(null);
  const [root, setRoot] = useState(''), [path, setPath] = useState(''), [watch, setWatch] = useState(true);
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const base = bases.some(b => b.knowledge_base_id === baseId) ? baseId : bases[0]?.knowledge_base_id || '';
  const endpoint = `/api/v1/knowledge-bases/${base}/folder/`;
  useEffect(() => {
    if (!base) return;
    const c = new AbortController(); setState(null); setError('');
    apiRequest<FolderState>(endpoint, token, { signal: c.signal }).then(value => {
      if (c.signal.aborted) return;
      setState(value); setRoot(value.folder?.root || value.roots[0] || ''); setPath(value.folder?.relative_path || ''); setWatch(value.folder?.watch ?? true);
    }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [token, endpoint, base]);
  async function send(suffix: string, body: Record<string, unknown>) {
    setBusy(true); setError('');
    try {
      const value = await apiRequest<FolderState>(endpoint + suffix, token, { method: 'POST', body: JSON.stringify(body) });
      setState(current => ({ roots: value.roots ?? current?.roots ?? [], folder: value.folder }));
      const built = value.folder?.last_result?.index_built && value.folder.last_index_id;
      if (built) onIndex(value.folder!.last_index_id!);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  if (!bases.length) return <p className="muted">Create a knowledge base first.</p>;
  const folder = state?.folder;
  return <div data-ui="form">
    <p className="muted">Keep a knowledge base in step with a folder on the server. Supported text, code, PDF and DOCX files are indexed; when files change, only those are re-extracted and a new index is built. Removed files leave the next index.</p>
    {error && <Notice role="alert" tone="error">{error}</Notice>}
    <div data-ui="field-grid">
      <Select label="Knowledge base" value={base} disabled={busy} onChange={e => setBaseId(e.target.value)}>{bases.map(b => <option key={b.knowledge_base_id} value={b.knowledge_base_id}>{b.name}</option>)}</Select>
    </div>
    {state && !state.roots.length && !folder ? <p className="muted">Folder sync is off. The installation owner can list allowed folders in MODELANVIL_KNOWLEDGE_FOLDER_ROOTS.</p> : state && <>
      {folder && <>
        <KeyValueList items={[{ label: 'Folder', value: `${folder.root}/${folder.relative_path}` }, { label: 'Files indexed', value: folder.file_count },
          { label: 'Last sync', value: folderSyncSummary(folder.last_result) }, { label: 'Automatic sync', value: folder.watch ? 'On (sync_knowledge_folders --watch)' : 'Off' }]} />
        {folder.last_error && <Notice role="alert" tone="error">Last sync failed: {folder.last_error}</Notice>}
        {!!folder.last_result?.skipped_count && <Disclosure summary="Skipped files" variant="quiet"><DataInspector value={folder.last_result.skipped} /></Disclosure>}
        <div data-ui="actions">
          <Button type="button" variant="primary" disabled={busy} onClick={() => void send('sync/', {})}>{busy ? 'Syncing…' : 'Sync now'}</Button>
          <Button type="button" disabled={busy} onClick={() => void send('unlink/', {})}>Stop syncing</Button>
        </div>
      </>}
      <Disclosure summary={folder ? 'Change folder' : 'Link a folder'} variant="quiet" open={!folder || undefined}>
        <form data-ui="form" onSubmit={e => { e.preventDefault(); void send('', { root, path: path.trim(), watch }); }}>
          <div data-ui="field-grid">
            <Select label="Folder root" value={root} disabled={busy} onChange={e => setRoot(e.target.value)}>{state.roots.map(r => <option key={r} value={r}>{r}</option>)}</Select>
            <TextControl label="Subfolder (optional)" value={path} maxLength={1024} disabled={busy} onChange={e => setPath(e.target.value)} placeholder="docs/handbook" />
          </div>
          <Checkbox label="Re-index automatically when files change" checked={watch} disabled={busy} onChange={e => setWatch(e.target.checked)} />
          <div data-ui="actions"><Button type="submit" disabled={busy || !root}>{folder ? 'Save and sync' : 'Link and sync'}</Button></div>
        </form>
      </Disclosure>
    </>}
  </div>;
}
