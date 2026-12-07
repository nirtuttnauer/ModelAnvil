/** Folder-synced knowledge bases: types and a one-line summary of the last sync. */
export interface FolderSyncResult { added?: string[]; changed?: string[]; removed?: string[]; unchanged?: number; skipped?: Record<string, string>; skipped_count?: number; files?: number; index_built?: boolean; index_id?: string | null; chunk_count?: number }
export interface KnowledgeFolder { folder_id: string; knowledge_base_id: string; root: string; relative_path: string; watch: boolean; chunk_size: number; chunk_overlap: number; file_count: number; last_index_id: string | null; last_checked_at: string | null; last_synced_at: string | null; last_result: FolderSyncResult; last_error: string | null }
export interface FolderState { folder: KnowledgeFolder | null; roots: string[] }

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 's'}`;

export function folderSyncSummary(result: FolderSyncResult | undefined): string {
  if (!result || result.files === undefined) return 'Not synced yet.';
  const parts = [['added', result.added?.length ?? 0], ['changed', result.changed?.length ?? 0], ['removed', result.removed?.length ?? 0]]
    .filter(([, count]) => count).map(([label, count]) => `${count} ${label}`);
  const skipped = result.skipped_count ? `, ${plural(result.skipped_count, 'file')} skipped` : '';
  if (!result.index_built) return `No changes across ${plural(result.files, 'file')}${skipped}.`;
  return `${parts.length ? parts.join(', ') : 'Rebuilt'}; new index with ${plural(result.chunk_count ?? 0, 'chunk')} from ${plural(result.files, 'file')}${skipped}.`;
}
