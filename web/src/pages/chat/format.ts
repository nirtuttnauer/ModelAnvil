import { t } from '../../i18n';
import type { Answer } from './types';

export const DEVICE_LABELS: Record<string, string> = { cpu: 'CPU', 'mps:0': 'Apple Silicon GPU (PyTorch)', 'mlx:0': 'Apple Silicon GPU (MLX)' };
export const UNSAVED = ['unsaved', 'expired', 'unavailable'];

export function answerText(answer: Answer, idle: string): string {
  return answer.text || (answer.status === 'idle' ? idle : answer.status === 'completed' ? 'The model stopped without generating text.'
    : answer.status === 'failed' || answer.status === 'stopped' ? 'No completed response.' : answer.status === 'pending' ? 'Waiting for the local runtime…' : 'Generating…');
}

export function answerMeta(answer: Answer): string {
  return `${answer.status}${answer.seconds ? ` · ${answer.seconds.toFixed(2)} seconds including model load` : ''}${answer.usage ? ` · ${answer.usage.prompt_tokens} input / ${answer.usage.completion_tokens} output tokens` : ''}`;
}

/** Who a finished reply is from, as read to screen readers. Blind comparisons stay anonymous. */
export function replyLabel(answer: Answer, count: number): string {
  if (answer.role === 'base') return t('chat.replied.base');
  if (answer.role === 'trained') return t('chat.replied.trained');
  return count > 1 ? t('chat.replied.anonymous') : t('chat.replied.assistant');
}

export function deviceOptions(values: string[]) {
  return values.map(value => ({ value, label: DEVICE_LABELS[value] || value }));
}
