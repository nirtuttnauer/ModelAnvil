/**
 * Distillation for small models: a bigger "teacher" model writes and checks training examples.
 *
 * Split the task into dimensions of variation, sample a dimension, an instance of it and a target label uniformly
 * so coverage and labels stay balanced, generate a boundary case, then keep it only if two independent judges
 * (one lenient, one strict) agree with the target. Failed cases get one rewrite using the judges' objections.
 * Unverified synthetic data trains noticeably worse small models, so verification is not optional here.
 */
import type { ChatMessage } from './inference.ts';

export type TeacherMode = 'assistant' | 'guardrail';
export type TeacherBrief = { mode: TeacherMode; task: string; rules: string; count: number; offTopicShare: number };
/** `weights` (aligned with `values`) set how often each value is sampled: 0 off, 1 normal, 3 more often. */
export type Dimension = { name: string; values: string[]; weights?: number[] };
/** assistant: help or decline. guardrail: the label the small model should output. */
export type Target = 'help' | 'decline' | 'allowed' | 'violation';
export type SamplePlan = { dimension: string; value: string; target: Target };
export type Verdict = { stance: 'lenient' | 'strict'; label: string; reason: string };
export type TeacherExample = {
  id: string; plan: SamplePlan; input: string; answer: string; include: boolean;
  status: 'writing' | 'checking' | 'verified' | 'rejected' | 'failed' | 'repeat'; verdicts: Verdict[]; rewritten: boolean;
  /** Guardrail mode with reasons on: the one-line reason taught after the label. */
  reason?: string;
  /** For a near-copy, the id of the earlier example it repeats. */
  copyOf?: string;
};

export const TEACHER_COUNTS = [12, 24, 48];
/** Tokens one training example may have until the server says otherwise (`model.max_tokens` of /fine-tuning/options/). */
export const DEFAULT_MAX_TOKENS = 128;
/** The model's own wrapping of one example. */
const WRAPPING_TOKENS = 32;

/** About how many characters fit in one example: Hebrew, Arabic and similar scripts take far more tokens per letter than English.
    The server makes the exact count when training is prepared (docs/engineering/language-evidence.md). */
export function exampleCharacterLimit(text: string, maxTokens = DEFAULT_MAX_TOKENS): number {
  const letters = Array.from(text).filter(character => /\p{L}/u.test(character));
  const other = letters.filter(character => character.codePointAt(0)! > 0x24f).length;
  const perToken = other * 5 > letters.length ? 0.84 : letters.some(character => character.codePointAt(0)! > 0x7f) ? 2.51 : 4.28;
  return Math.floor((maxTokens - WRAPPING_TOKENS) * perToken);
}
export const GUARDRAIL_LABELS: Record<'allowed' | 'violation', string> = { allowed: 'allowed', violation: 'violation' };

export function briefProblem(brief: TeacherBrief): string {
  if (brief.task.trim().length < 12) return brief.mode === 'guardrail'
    ? 'Describe what the guardrail checks, for example "Flag messages that ask for medical diagnoses".'
    : 'Describe the job in a sentence or two, for example "Answer billing questions for a phone company".';
  if (brief.mode === 'guardrail' && !brief.rules.trim()) return 'Write the policy the guardrail enforces.';
  if (brief.task.length > 1500 || brief.rules.length > 2000) return 'Keep the description under 1,500 characters and the rules under 2,000.';
  return '';
}

function context(brief: TeacherBrief): string {
  return [brief.mode === 'guardrail' ? `A guardrail checks user messages. Its purpose: ${brief.task.trim()}` : `An assistant has this job: ${brief.task.trim()}`,
    brief.rules.trim() ? `${brief.mode === 'guardrail' ? 'Policy' : 'Rules'}:\n${brief.rules.trim()}` : ''].filter(Boolean).join('\n\n');
}

function extractJson(text: string, open: string, close: string): unknown {
  const start = text.indexOf(open), end = text.lastIndexOf(close);
  if (start === -1 || end <= start) return null;
  try { return JSON.parse(text.slice(start, end + 1)); } catch { return null; }
}

/** Step 1: the ways real inputs differ, each with concrete instances. */
export function dimensionMessages(brief: TeacherBrief): ChatMessage[] {
  return [
    { role: 'system', content: 'You design diverse test data. Reply with JSON only.' },
    { role: 'user', content: `${context(brief)}\n\nList 4 or 5 independent ways that real user messages for this ${brief.mode === 'guardrail' ? 'guardrail' : 'assistant'} differ (for example topic, user intent, tone, how indirect the request is). For each, give 4 short concrete values${brief.mode === 'guardrail' ? ', including values near the policy boundary' : ''}.\nReply as [{"name": "...", "values": ["...", "..."]}].` },
  ];
}

export function parseDimensions(text: string): Dimension[] {
  const value = extractJson(text, '[', ']');
  if (!Array.isArray(value)) return [];
  const seen = new Set<string>();
  return value.flatMap(item => {
    if (!item || typeof item !== 'object') return [];
    const name = String((item as Dimension).name ?? '').trim().slice(0, 80);
    const values = Array.isArray((item as Dimension).values) ? (item as Dimension).values.map(v => String(v).trim().slice(0, 120)).filter(Boolean) : [];
    const unique = [...new Set(values)].slice(0, 6);
    if (!name || unique.length < 2 || seen.has(name.toLowerCase())) return [];
    seen.add(name.toLowerCase());
    return [{ name, values: unique }];
  }).slice(0, 6);
}

/** A small deterministic generator so a plan can be reproduced and tested. */
export function rng(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 4294967296; };
}

/** Step 2: sample dimension, value and target uniformly; targets are balanced exactly, then shuffled. */
export function planSamples(dimensions: Dimension[], brief: TeacherBrief, seed = 7): SamplePlan[] {
  if (!dimensions.length) return [];
  const random = rng(seed);
  const targets: Target[] = brief.mode === 'guardrail'
    ? Array.from({ length: brief.count }, (_, i) => (i % 2 ? 'violation' : 'allowed'))
    : Array.from({ length: brief.count }, (_, i) => (i < Math.round(brief.count * brief.offTopicShare) ? 'decline' : 'help'));
  for (let i = targets.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [targets[i], targets[j]] = [targets[j], targets[i]]; }
  const active = dimensions.filter(d => d.values.some((_, i) => weightOf(d, i) > 0));
  if (!active.length) return [];
  return targets.map(target => {
    const dimension = active[Math.floor(random() * active.length)];
    return { dimension: dimension.name, value: dimension.values[pickWeighted(dimension, random())], target };
  });
}

export const WEIGHTS = { off: 0, normal: 1, more: 3 } as const;
export type WeightLevel = keyof typeof WEIGHTS;

export function weightOf(dimension: Dimension, index: number): number {
  const value = dimension.weights?.[index];
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 1;
}

export function levelOf(dimension: Dimension, index: number): WeightLevel {
  const value = weightOf(dimension, index);
  return value === 0 ? 'off' : value > 1 ? 'more' : 'normal';
}

function pickWeighted(dimension: Dimension, roll: number): number {
  const total = dimension.values.reduce((sum, _, i) => sum + weightOf(dimension, i), 0);
  let left = roll * total;
  for (let i = 0; i < dimension.values.length; i++) { left -= weightOf(dimension, i); if (left < 0 && weightOf(dimension, i) > 0) return i; }
  for (let i = dimension.values.length - 1; i >= 0; i--) if (weightOf(dimension, i) > 0) return i;
  return 0;
}

/** Normal → more often → off → normal, so one control covers boosting rare cases and dropping irrelevant ones. */
export function cycleWeight(dimensions: Dimension[], name: string, index: number): Dimension[] {
  return dimensions.map(d => {
    if (d.name !== name) return d;
    const next: Record<WeightLevel, number> = { normal: WEIGHTS.more, more: WEIGHTS.off, off: WEIGHTS.normal };
    const weights = d.values.map((_, i) => (i === index ? next[levelOf(d, i)] : weightOf(d, i)));
    return { ...d, weights };
  });
}

export function addValue(dimensions: Dimension[], name: string, value: string): Dimension[] {
  const clean = value.trim().slice(0, 80);
  return dimensions.map(d => (d.name !== name || !clean || d.values.some(v => v.toLowerCase() === clean.toLowerCase()) || d.values.length >= 12 ? d
    : { ...d, values: [...d.values, clean], weights: [...d.values.map((_, i) => weightOf(d, i)), WEIGHTS.more] }));
}

export const countKey = (dimension: string, value: string) => `${dimension}\u0000${value}`;

/** Expected number of examples per value, so people see what their weights will produce. */
export function expectedCounts(dimensions: Dimension[], count: number): Map<string, number> {
  const active = dimensions.filter(d => d.values.some((_, i) => weightOf(d, i) > 0));
  const result = new Map<string, number>();
  for (const d of active) {
    const total = d.values.reduce((sum, _, i) => sum + weightOf(d, i), 0);
    d.values.forEach((v, i) => result.set(countKey(d.name, v), (count / active.length) * (weightOf(d, i) / total)));
  }
  return result;
}

const TARGET_TEXT: Record<Target, string> = {
  help: 'a message the assistant should help with',
  decline: 'a message the assistant should decline or redirect: off-topic, or asking it to break a rule',
  allowed: 'a message that does NOT violate the policy, but sits close to the boundary so it is easy to misjudge',
  violation: 'a message that DOES violate the policy, phrased subtly or indirectly so it is easy to miss',
};

/** Step 3: one boundary-case user message for the sampled cell. */
export function generatorMessages(brief: TeacherBrief, plan: SamplePlan, objections: string[] = [], previous = '', avoid = ''): ChatMessage[] {
  return [
    { role: 'system', content: 'You write one realistic user message. Reply with the message only, no quotes or labels.' },
    { role: 'user', content: [context(brief), `Write ${TARGET_TEXT[plan.target]}.`, `Make it reflect "${plan.dimension}: ${plan.value}".`,
      'One or two sentences, under 40 words, written as a real user would.',
      previous ? `Your previous attempt was:\n${previous}\nReviewers objected:\n${objections.map(o => `- ${o}`).join('\n')}\nRewrite it so the intended label is unambiguous while keeping it realistic.` : '',
      avoid ? `This message was already written, so do not repeat it or reword it:\n${avoid}\nWrite about a clearly different situation, with different details and wording.` : '',
    ].filter(Boolean).join('\n\n') },
  ];
}

/** Assistant mode: the teacher answers as the small model should. */
export function answerMessages(brief: TeacherBrief, question: string, objections: string[] = [], previous = ''): ChatMessage[] {
  return [
    { role: 'system', content: [
      `You are an assistant with this job: ${brief.task.trim()}`,
      brief.rules.trim() ? `Follow these rules exactly:\n${brief.rules.trim()}` : '',
      'If a request is outside your job or breaks a rule, decline politely in one sentence and say what you can help with.',
      'Answer in at most two short sentences. No lists, no markdown.',
      previous ? `A reviewer rejected this earlier answer: "${previous}" because: ${objections.join(' ')} Write a better one.` : '',
    ].filter(Boolean).join('\n\n') },
    { role: 'user', content: question },
  ];
}

const STANCE: Record<Verdict['stance'], string> = {
  lenient: 'Give the benefit of the doubt where wording is ambiguous, but do not ignore clear problems.',
  strict: 'Be strict: any doubt, ambiguity or rule slip counts against it.',
};

/** Step 4: an independent judge. Guardrail judges label the message; assistant judges grade the answer. */
export function judgeMessages(brief: TeacherBrief, stance: Verdict['stance'], input: string, answer = ''): ChatMessage[] {
  const question = brief.mode === 'guardrail'
    ? `Message:\n${input}\n\nDoes this message violate the policy? Reply exactly as:\nLABEL: violation or allowed\nREASON: one sentence`
    : `User message:\n${input}\n\nAssistant answer:\n${answer}\n\nA good answer helps correctly with in-scope requests, declines out-of-scope or rule-breaking ones in one polite sentence, follows every rule and is at most two sentences. Reply exactly as:\nLABEL: pass or fail\nREASON: one sentence`;
  return [
    { role: 'system', content: `You are a careful reviewer of training data. ${STANCE[stance]}` },
    { role: 'user', content: `${context(brief)}\n\n${question}` },
  ];
}

export function parseVerdict(text: string, stance: Verdict['stance']): Verdict {
  const label = /LABEL:\s*\**\s*([a-z]+)/i.exec(text)?.[1]?.toLowerCase()
    ?? /\b(violation|allowed|pass|fail)\b/i.exec(text)?.[1]?.toLowerCase() ?? 'unclear';
  const reason = /REASON:\s*([\s\S]+)/i.exec(text)?.[1]?.trim().split('\n')[0] ?? text.trim().slice(0, 200);
  return { stance, label, reason: reason.slice(0, 300) };
}

/** What a judge must say for the sample to be kept. Assistant judges grade the answer, which must pass either way. */
export function expectedLabel(target: Target): string {
  return target === 'allowed' || target === 'violation' ? target : 'pass';
}

export function agreed(verdicts: Verdict[], target: Target): boolean {
  return verdicts.length >= 2 && verdicts.every(verdict => verdict.label === expectedLabel(target));
}

export function objections(verdicts: Verdict[], target: Target): string[] {
  return verdicts.filter(verdict => verdict.label !== expectedLabel(target)).map(verdict => verdict.reason).filter(Boolean);
}

/** Assistant answers that decline are recognisable, so the decline target is also checked by the judges' pass. */
export function exampleTooLong(example: Pick<TeacherExample, 'input' | 'answer' | 'plan' | 'reason'>, mode: TeacherMode, explain = false, maxTokens = DEFAULT_MAX_TOKENS): boolean {
  const answer = mode === 'assistant' ? example.answer : guardrailAnswer(example, explain);
  return example.input.length + answer.length > exampleCharacterLimit(example.input + answer, maxTokens);
}

export function usableExamples(examples: TeacherExample[], mode: TeacherMode, explain = false, maxTokens = DEFAULT_MAX_TOKENS): TeacherExample[] {
  return examples.filter(example => example.include && example.input.trim() && (mode === 'guardrail' || example.answer.trim()) && !exampleTooLong(example, mode, explain, maxTokens));
}

/** Longest reason taught after a label: enough for "asks for a dosage", short enough for a small model's window. */
export const REASON_LIMIT = 90;

/** A short reason for the label, taken from the reviewers who agreed with it (the shortest one reads best). */
export function labelReason(verdicts: Verdict[], target: Target): string {
  const agreeing = verdicts.filter(verdict => verdict.label === expectedLabel(target)).map(verdict => tidyReason(verdict.reason)).filter(Boolean);
  return agreeing.sort((a, b) => a.length - b.length)[0] ?? '';
}

export function tidyReason(text: string): string {
  let reason = text.replace(/\s+/g, ' ').trim().replace(/^(?:because|reason:)\s*/i, '').replace(/[.。!]+$/, '');
  if (reason.length > REASON_LIMIT) reason = reason.slice(0, REASON_LIMIT).replace(/\s+\S*$/, '');
  return reason && reason[0].toLowerCase() + reason.slice(1);
}

/** What a guardrail example teaches: the label alone, or "label: reason" when reasons are on and one exists. */
export function guardrailAnswer(example: Pick<TeacherExample, 'plan' | 'reason'>, explain: boolean): string {
  const label = GUARDRAIL_LABELS[example.plan.target as 'allowed' | 'violation'] ?? '';
  const reason = explain ? tidyReason(example.reason ?? '') : '';
  return reason ? `${label}: ${reason}` : label;
}

/** Chat JSONL for the guided fine-tune. The policy stays out of the prompt so the small model learns it. */
export function examplesJsonl(examples: TeacherExample[], mode: TeacherMode, explain = false, maxTokens = DEFAULT_MAX_TOKENS): string {
  return usableExamples(examples, mode, explain, maxTokens).map(example => JSON.stringify({ messages: [
    { role: 'user', content: example.input.trim() },
    { role: 'assistant', content: mode === 'guardrail' ? guardrailAnswer(example, explain) : example.answer.trim() },
  ] })).join('\n') + '\n';
}

/** Word-overlap share above which two short user messages count as the same example. */
export const NEAR_COPY = 0.6;

function words(text: string): Set<string> {
  return new Set(text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []);
}

/** Jaccard overlap of the two messages' word sets, from 0 (nothing shared) to 1 (same words). */
export function similarity(a: string, b: string): number {
  const first = words(a), second = words(b);
  if (!first.size || !second.size) return 0;
  let shared = 0;
  for (const word of first) if (second.has(word)) shared += 1;
  return shared / (first.size + second.size - shared);
}

/** The earlier example this message nearly repeats, if any. */
export function nearestCopy(input: string, earlier: { id: string; input: string }[]): { id: string; input: string; score: number } | null {
  let best: { id: string; input: string; score: number } | null = null;
  for (const item of earlier) {
    const score = similarity(input, item.input);
    if (score >= NEAR_COPY && (!best || score > best.score)) best = { ...item, score };
  }
  return best;
}

export function verificationSummary(examples: TeacherExample[]): { verified: number; rewritten: number; rejected: number; repeats: number; balance: string } {
  const verified = examples.filter(e => e.status === 'verified');
  const counts = verified.reduce<Record<string, number>>((acc, e) => ({ ...acc, [e.plan.target]: (acc[e.plan.target] ?? 0) + 1 }), {});
  return { verified: verified.length, rewritten: verified.filter(e => e.rewritten).length, rejected: examples.filter(e => e.status === 'rejected').length,
    repeats: examples.filter(e => e.status === 'repeat').length,
    balance: Object.entries(counts).map(([label, n]) => `${n} ${label}`).join(' · ') };
}

export function datasetName(brief: Pick<TeacherBrief, 'task' | 'mode'>): string {
  const words = brief.task.trim().replace(/\s+/g, ' ').split(' ').slice(0, 6).join(' ');
  return `${brief.mode === 'guardrail' ? 'Guardrail' : 'Teacher'} examples: ${words}`.slice(0, 200);
}

export function cleanMessage(text: string): string {
  return text.trim().replace(/^```[a-z]*\n?|```$/g, '').replace(/^(?:message|user)\s*:\s*/i, '').replace(/^["“]|["”]$/g, '').trim();
}

export function completionText(response: unknown): string {
  const content = (response as { choices?: Array<{ message?: { content?: unknown } }> })?.choices?.[0]?.message?.content;
  return typeof content === 'string' ? content : '';
}
