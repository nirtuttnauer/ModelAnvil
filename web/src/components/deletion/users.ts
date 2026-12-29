import type { User } from '../../api/deletion';
import { getLocale, t, type MessageKey } from '../../i18n';

const USERS = ['build', 'deployment', 'training', 'model', 'dataset', 'evaluation', 'app_feedback', 'research', 'recipe', 'shared', 'release', 'labeling', 'examples', 'test', 'source', 'chat', 'file'];

/** A training has no name, so the server names it by its start in UTC. The person reads their own time. */
export function called({ kind, name }: { kind: string; name: string }) {
  const at = kind === 'training' ? new Date(`${name.replace(' ', 'T')}Z`) : null;
  return at && !Number.isNaN(at.getTime()) ? at.toLocaleString(getLocale(), { dateStyle: 'medium', timeStyle: 'short' }) : name;
}

/** What uses something, in words, with the project it is in when that is another one. */
export function userText(user: User): string {
  const kind = t(`delete.user.${USERS.includes(user.kind) ? user.kind : 'record'}` as MessageKey, { name: called(user) });
  const text = user.name && user.kind !== 'training' ? t('delete.user.named', { kind, name: user.name }) : kind;
  return user.project ? t('delete.user.elsewhere', { user: text, project: user.project }) : text;
}
