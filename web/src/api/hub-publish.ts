/** Publishing a finished fine-tune to the project's connected Hugging Face account. */
export interface HubPublication { repo_id: string; revision: string; private: boolean; created: boolean }
export interface HubPublishStatus {
  can_publish: boolean; reasons: string[]; owners: string[]; suggested_repo: string | null;
  publications: HubPublication[]; public_allowed: boolean;
}
export interface HubPublishReceipt extends HubPublication { url: string; files: { name: string; byte_size: number }[] }

export const publishPath = (runId: string) => `/api/v1/training-runs/${encodeURIComponent(runId)}/hub-publish/`;

const NAME = /^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?$/;

/** What is wrong with a target repository, or '' when it can be submitted. */
export function repoProblem(repo: string, owners: string[]): string {
  const [owner, name, extra] = repo.trim().split('/');
  if (!owner || !name || extra !== undefined) return 'Use owner/name, for example nir/support-slm.';
  if (!NAME.test(owner) || !NAME.test(name) || name.includes('..')) return 'Use letters, numbers, dots, dashes and underscores.';
  if (owners.length && !owners.includes(owner)) return `Publish to ${owners.length === 1 ? owners[0] : `one of ${owners.join(', ')}`}.`;
  return '';
}

/** Where to send someone to fix the first blocker. */
export function blockerLink(reason: string): { href: string; label: string } | null {
  if (/Connect a Hugging Face account|can only read/.test(reason)) return { href: '#models?tab=discover', label: 'Connect Hugging Face' };
  return null;
}
