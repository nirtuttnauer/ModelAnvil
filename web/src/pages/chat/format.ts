import { statusLabel } from '../../api/status';
import { t } from '../../i18n';
import type { Answer } from './types';

export const DEVICE_LABELS: Record<string, string> = { cpu: 'CPU', 'mps:0': 'Apple Silicon GPU (PyTorch)', 'mlx:0': 'Apple Silicon GPU (MLX)' };
export const UNSAVED = ['unsaved', 'expired', 'unavailable'];

export function answerText(answer: Answer, idle: string): string {
  return answer.text || (answer.status === 'idle' ? idle : answer.status === 'completed' ? t('chat.noText')
    : answer.status === 'failed' || answer.status === 'stopped' ? t('chat.noResponse') : answer.status === 'pending' ? t('play.waiting') : t('play.answering'));
}

export function usageText(usage: { prompt_tokens: number; completion_tokens: number }): string {
  return t('play.usage', { input: usage.prompt_tokens, output: usage.completion_tokens });
}

export function answerMeta(answer: Answer): string {
  return [statusLabel(answer.status), answer.seconds ? t('play.seconds', { seconds: answer.seconds.toFixed(2) }) : '', answer.usage ? usageText(answer.usage) : ''].filter(Boolean).join(' · ');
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
