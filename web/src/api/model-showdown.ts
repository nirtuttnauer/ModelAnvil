// Small model vs big model: the same questions, timed and priced, so the case for a fine-tuned SLM is concrete.
import { t } from '../i18n/index.ts';
import type { ChatMessage } from './inference.ts';
import { speedStats, type Timing } from './generation-stats.ts';

export type Side = 'small' | 'big';
export type Grade = 'kept' | 'worse';
export interface Attempt { text: string; timing?: Timing; promptTokens: number | null; completionTokens: number | null; totalSeconds: number | null; error?: string }
export interface ShowdownRow { id: string; question: string; small?: Attempt; big?: Attempt; grade?: Grade | null; reason?: string; status: 'waiting' | 'running' | 'grading' | 'done' }
export interface SideSummary { answered: number; firstToken: number | null; tokensPerSecond: number | null; totalSeconds: number | null; promptTokens: number | null; outputTokens: number | null }
export interface Prices { input: number; output: number }

export const MAX_QUESTIONS = 12;
export const MONTHLY_REQUESTS = [10_000, 100_000, 1_000_000];
/** A placeholder hosted-model price per million tokens; the user edits it to match their provider. */
export const EXAMPLE_PRICES: Prices = { input: 0.25, output: 2 };

export function parseQuestions(text: string): string[] {
  const seen = new Set<string>();
  return text.split('\n').map(line => line.replace(/^\s*(?:[-*•]|\d+[.)])\s*/, '').trim())
    .filter(line => line && !seen.has(line) && seen.add(line)).slice(0, MAX_QUESTIONS);
}

export function median(values: number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b), mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

const mean = (values: number[]) => values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
const numbers = (values: (number | null | undefined)[]) => values.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));

/** Medians for latency (robust to one cold start), means for token counts (they drive cost). */
export function summarizeSide(rows: ShowdownRow[], side: Side): SideSummary {
  const attempts = rows.map(r => r[side]).filter((a): a is Attempt => !!a && !a.error && !!a.timing?.firstTokenAt);
  const stats = attempts.map(a => speedStats(a.timing, a.completionTokens));
  return {
    answered: attempts.length,
    firstToken: median(numbers(stats.map(s => s.firstTokenSeconds))),
    tokensPerSecond: median(numbers(stats.map(s => s.tokensPerSecond))),
    totalSeconds: median(numbers(attempts.map(a => a.totalSeconds))),
    promptTokens: mean(numbers(attempts.map(a => a.promptTokens))),
    outputTokens: mean(numbers(stats.map(s => s.outputTokens))),
  };
}

export function costPerRequest(summary: SideSummary, prices: Prices): number | null {
  if (summary.promptTokens === null && summary.outputTokens === null) return null;
  return ((summary.promptTokens ?? 0) * prices.input + (summary.outputTokens ?? 0) * prices.output) / 1_000_000;
}

/** How many times better the small model is; for latency lower is better, for rate higher is better. */
export function ratio(small: number | null, big: number | null, lowerIsBetter: boolean): number | null {
  if (small === null || big === null || small <= 0 || big <= 0) return null;
  return lowerIsBetter ? big / small : small / big;
}

export function formatRatio(value: number | null): string {
  if (value === null) return '—';
  if (value >= 0.95 && value < 1.05) return t('showdown.same');
  return value >= 1 ? t('showdown.faster', { times: formatMultiplier(value) }) : t('showdown.slower', { times: formatMultiplier(1 / value) });
}

/** 5.04 → "5.0×", 12.3 → "12×". */
export function formatMultiplier(value: number): string {
  return `${value >= 10 ? value.toFixed(0) : value.toFixed(1)}×`;
}

export function formatMoney(value: number | null): string {
  if (value === null) return '—';
  if (value === 0) return '$0';
  if (value < 0.01) return `$${value.toPrecision(2)}`;
  return value >= 1000 ? `$${Math.round(value).toLocaleString('en-US')}` : `$${value.toFixed(2)}`;
}

export function gradeMessages(question: string, reference: string, candidate: string): ChatMessage[] {
  return [
    { role: 'system', content: 'You compare two answers to the same question. Answer A comes from a large reference model. Answer B comes from a small model. Decide whether B is as useful and correct as A for the person asking. Shorter is fine if nothing important is missing. Reply with KEPT or WORSE on the first line, then one short sentence explaining why.' },
    { role: 'user', content: `Question:\n${question}\n\nAnswer A:\n${reference}\n\nAnswer B:\n${candidate}` },
  ];
}

export function parseGrade(text: string): { grade: Grade | null; reason: string } {
  const trimmed = text.trim();
  const first = trimmed.split('\n')[0] ?? '';
  const grade = /\bKEPT\b/i.test(first) ? 'kept' : /\bWORSE\b/i.test(first) ? 'worse' : null;
  const reason = trimmed.replace(/^\s*\**\s*(KEPT|WORSE)\b\**[\s:.\-–—]*/i, '').split('\n').map(s => s.trim()).filter(Boolean).join(' ');
  return { grade, reason };
}

export function qualityKept(rows: ShowdownRow[]): { kept: number; graded: number } {
  const graded = rows.filter(r => r.grade);
  return { kept: graded.filter(r => r.grade === 'kept').length, graded: graded.length };
}

/** Questions where the judge found the small answer worse and the big model gave a usable answer. */
export function missedRows(rows: ShowdownRow[]): ShowdownRow[] {
  return rows.filter(r => r.grade === 'worse' && !!r.big?.text.trim() && !r.big.error);
}

/** A training example that teaches the small model the big model's answer. */
export function exampleFromMiss(row: ShowdownRow, bigModelName: string): { messages: ChatMessage[]; model_name: string; edited: boolean; conversation_id: null } {
  return { messages: [{ role: 'user', content: row.question }, { role: 'assistant', content: (row.big?.text ?? '').trim() }],
    model_name: bigModelName.slice(0, 180), edited: false, conversation_id: null };
}

/** Distinct recent user questions from captured app traffic, one line each, newest first. */
export function trafficQuestions(exchanges: { messages: ChatMessage[] }[], limit = MAX_QUESTIONS): string[] {
  const seen = new Set<string>(), out: string[] = [];
  for (const exchange of exchanges) {
    const question = [...exchange.messages].reverse().find(m => m.role === 'user')?.content.replace(/\s+/g, ' ').trim() ?? '';
    const key = question.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
    if (!key || seen.has(key)) continue;
    seen.add(key); out.push(question);
    if (out.length >= limit) break;
  }
  return out;
}
