import { apiPage, apiRequest, authHeaders, getActiveProjectId, apiPath, ApiRequestError } from './client.ts';
import type { MessageKey } from '../i18n/index.ts';
import type { TeacherOption } from './model-spec.ts';

export type Tool = 'choose' | 'mark' | 'write';
export type Kind = 'text' | 'image' | 'svg' | 'video' | 'audio';
export type ItemState = 'open' | 'talk' | 'agreed' | 'decided';
export type Box = { x: number; y: number; w: number; h: number };
/** A part somebody marked: characters of a text, a box on an image, a shape of a drawing, or a stretch of a recording. */
export type Mark = { label: string; start?: number; end?: number; part?: number; from?: number; to?: number } & Partial<Box>;
export type Answer = { labels?: string[]; marks?: Mark[]; text?: string; unsure?: true };
export type RoundPerson = { id: string; name: string; answered: boolean };
export type Round = { item: string; phase: 'answer' | 'talk'; leader: string; done: number; people: RoundPerson[] };
export type Progress = { items: number; settled: number; talk: number; checks?: number };
export type Room = {
  room_id: string; name: string; question: string; tool: Tool; labels: string[]; several: boolean; guide: string; answers_needed: number;
  decisions: { text: string; item: number; by: string }[]; helper?: string; together: Round | null; progress: Progress; trainable: '' | 'answers' | 'kinds' | 'none'; created_by: string;
};
export type ItemRow = { item_id: string; number: number; kind: Kind; name: string; text: string; state: ItemState; media: string | null; people: number; is_check?: boolean };
export type Item = {
  item_id: string; room_id: string; number: number; kind: Kind; name: string; text: string; media: string | null; state: ItemState;
  final: Answer | null; settled_by: string; mine: Answer | null;
  /** A check item has a known expected answer; the result appears once this person answers. */
  is_check?: boolean; check_result?: { correct: boolean; expected: Answer } | null;
  /** What a model would answer. Absent while this person should answer first. */
  suggestion?: { value: Answer; sure: boolean; by: string } | null;
  answers: { person: string; name: string; value: Answer | null }[];
  comments: { comment_id: string; person: string; name: string; text: string; created_at: string }[];
};
export type Added = { added: number; repeated: number; refused: { name: string; why: string }[]; columns: string[]; column: string };
export type Report = {
  people: { name: string; answers: number; compared: number; matched: number; checks_answered?: number; checks_correct?: number }[];
  compared: number; matched: number;
  mixed_up: { labels: string[]; times: number }[]; labels: { label: string; items: number }[];
  checks?: { total: number; answered: number; correct: number };
  /** How a model's suggestions did: where nobody had seen them before answering, and where people had. */
  model?: { unseen: { right: number; of: number }; seen: { kept: number; of: number }; differ: { suggested: string; answer: string; times: number }[] };
};
export type Suggesting = {
  on: boolean; able: '' | 'tool' | 'kinds' | 'none'; name?: string; provider?: string; left: number; unsure?: number; sure?: number; working?: string;
  made?: number; busy?: boolean; outside?: TeacherOption[];
};
export type Group = { label: string; count: number; items: { item_id: string; number: number; text: string; odd: boolean }[] };
export type RoomDraft = Pick<Room, 'name' | 'question' | 'tool' | 'labels' | 'several' | 'answers_needed' | 'guide'>;

/** Tells an open room that a teammate changed something. */
export const LABELING_EVENT = 'modelanvil:labeling';
const ROOMS = '/api/v1/labeling-rooms/';
const room = (id: string, step = '') => `${ROOMS}${encodeURIComponent(id)}/${step}`;
const item = (id: string, step = '') => `/api/v1/labeling-items/${encodeURIComponent(id)}/${step}`;
const post = (body: unknown = {}): RequestInit => ({ method: 'POST', body: JSON.stringify(body) });

export const loadRooms = async (token: string, signal?: AbortSignal) => (await apiPage<Room>(ROOMS, token, signal)).results;
export const loadRoom = (token: string, id: string, signal?: AbortSignal) => apiRequest<Room>(room(id), token, { signal });
export const openRoom = (token: string, draft: RoomDraft) => apiRequest<Room>(ROOMS, token, post(draft));
export const changeRoom = (token: string, id: string, draft: Partial<RoomDraft>) => apiRequest<Room>(room(id), token, { method: 'PATCH', body: JSON.stringify(draft) });
export const deleteRoom = (token: string, id: string) => apiRequest<void>(room(id), token, { method: 'DELETE' });
export const loadReport = (token: string, id: string, signal?: AbortSignal) => apiRequest<Report>(room(id, 'report/'), token, { signal });
export const makeExamples = (token: string, id: string) => apiRequest<{ name: string; rows: number; left_out: number }>(room(id, 'examples/'), token, post());
export const loadItems = (token: string, id: string, query: { show?: string; page?: number; number?: number }, signal?: AbortSignal) =>
  apiRequest<{ count: number; page_size: number; results: ItemRow[] }>(
    room(id, `items/?${new URLSearchParams(Object.entries(query).map(([key, value]) => [key, String(value)]))}`), token, { signal });
export const nextItem = async (token: string, id: string, after = 0, skipped: number[] = []) => (await apiRequest<{ item: Item | null }>(room(id, 'next/'), token, post({ after, skipped }))).item;
export const loadSuggesting = (token: string, id: string, signal?: AbortSignal) => apiRequest<Suggesting>(room(id, 'suggest/'), token, { signal });
export const stepSuggesting = (token: string, id: string, step: 'start' | 'work' | 'stop', model = '') => apiRequest<Suggesting>(room(id, 'suggest/'), token, post({ step, model }));
export const loadGroups = async (token: string, id: string, signal?: AbortSignal) => (await apiRequest<{ groups: Group[] }>(room(id, 'groups/'), token, { signal })).groups;
export const acceptGroup = async (token: string, id: string, items: string[]) => (await apiRequest<{ accepted: number }>(room(id, 'groups/'), token, post({ items }))).accepted;
export const proposeRule = async (token: string, id: string, suggested: string, answer: string) => (await apiRequest<{ text: string }>(room(id, 'rule/'), token, post({ suggested, answer }))).text;
export const stepTogether = (token: string, id: string, step: 'start' | 'here' | 'leave' | 'show' | 'next' | 'stop', at = '', keepalive = false) =>
  apiRequest<{ together: Round | null; progress: Progress }>(room(id, 'together/'), token, { ...post({ step, item: at }), keepalive });
export const loadItem = (token: string, id: string, signal?: AbortSignal) => apiRequest<Item>(item(id), token, { signal });
export const sendAnswer = (token: string, id: string, value: Answer, size?: [number, number]) => apiRequest<Item>(item(id, 'answer/'), token, post({ value, size }));
export const decide = (token: string, id: string, value: Answer) => apiRequest<Item>(item(id, 'decide/'), token, post({ value }));
export const undecide = (token: string, id: string) => apiRequest<Item>(item(id, 'undecide/'), token, post());
export const comment = (token: string, id: string, text: string, guide: boolean) => apiRequest<Item>(item(id, 'comments/'), token, post({ text, guide }));
export const removeItem = (token: string, id: string) => apiRequest<void>(item(id), token, { method: 'DELETE' });

const BATCH_FILES = 20, BATCH_BYTES = 40 * 1024 * 1024;
/** Many files go in several requests, so progress shows and one large video does not hold back the rest. */
export function batches(files: File[]): File[][] {
  const result: File[][] = [];
  let bytes = 0;
  for (const file of files) {
    const last = result.at(-1);
    if (last && last.length < BATCH_FILES && bytes + file.size <= BATCH_BYTES) { last.push(file); bytes += file.size; }
    else { result.push([file]); bytes = file.size; }
  }
  return result;
}

const nothing = (): Added => ({ added: 0, repeated: 0, refused: [], columns: [], column: '' });
export async function addFiles(token: string, id: string, files: File[], onProgress: (done: number) => void = () => {}): Promise<Added> {
  const total = nothing();
  let done = 0;
  for (const part of batches(files)) {
    const body = new FormData();
    part.forEach(file => body.append('files', file));
    const found = await apiRequest<Added>(room(id, 'items/'), token, { method: 'POST', body });
    total.added += found.added; total.repeated += found.repeated; total.refused.push(...found.refused);
    if (found.column) { total.columns = found.columns; total.column = found.column; }
    onProgress(done += part.length);
  }
  return total;
}
export const addTexts = (token: string, id: string, texts: string[]) => apiRequest<Added>(room(id, 'items/'), token, post({ texts }));
/** Add text items with known expected answers (an engineer's job). */
export const addChecks = (token: string, id: string, checks: { text: string; value: Answer }[]) =>
  apiRequest<Added>(room(id, 'checks/'), token, post({ checks }));

export async function saveLabels(token: string, value: Room, as: 'jsonl' | 'csv' | 'coco'): Promise<void> {
  const headers = authHeaders(token), project = getActiveProjectId();
  if (project) headers.set('X-Project-ID', project);
  const response = await fetch(apiPath(room(value.room_id, `export/?as=${as}`)), { headers, redirect: 'error' });
  if (!response.ok) throw new ApiRequestError((await response.json().catch(() => null))?.error?.message ?? `Download failed (HTTP ${response.status}).`, response.status);
  const link = document.createElement('a');
  link.href = URL.createObjectURL(await response.blob());
  link.download = `${value.name.replace(/[\\/:*?"<>|]+/g, ' ').trim() || 'labels'}.${as === 'coco' ? 'json' : as}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

/** `#label/<room>/<item number>`: people on the same item see each other's pointers. */
export function roomInHash(hash: string): { room: string; number: number } {
  const [page, id = '', number = ''] = hash.replace(/^#/, '').split('?')[0].split('/');
  return page === 'label' && /^[\da-f-]{36}$/i.test(id) ? { room: id, number: /^\d{1,6}$/.test(number) ? Number(number) : 0 } : { room: '', number: 0 };
}

/** Labels typed or pasted in one go, separated by commas, new lines or semicolons. */
export function splitLabels(text: string): string[] {
  return [...new Set(text.split(/[,;\n،]+/).map(label => label.trim().slice(0, 60)).filter(Boolean))];
}

export function emptyAnswer(tool: Tool): Answer { return tool === 'choose' ? { labels: [] } : tool === 'mark' ? { marks: [] } : { text: '' }; }
/** What an answer starts from: what this person said, or marks and several labels a model suggested, to correct. One label is never chosen for anybody. */
export function startingAnswer(value: Pick<Room, 'tool' | 'several'>, item: Item | null): Answer {
  return item?.mine ?? (item?.suggestion && (value.tool === 'mark' || value.several) ? item.suggestion.value : emptyAnswer(value.tool));
}
/** Nothing to mark is an answer. Nothing chosen or written is not. */
export function ready(answer: Answer): boolean { return !!answer.unsure || !!answer.marks || !!answer.labels?.length || !!answer.text?.trim(); }
/** An answer as plain words, for a message that names it. */
export function answerWords(answer: Answer): string {
  if (answer.unsure) return '';
  if (answer.text !== undefined) return answer.text;
  if (answer.labels) return answer.labels.join(', ');
  return answer.marks?.map(mark => mark.label).join(', ') ?? '';
}

/** Text split at the edges of its marks. Positions count characters as the server does, so an emoji is one. */
export function pieces(text: string, marks: Mark[]): { start: number; text: string; marks: Mark[] }[] {
  const letters = Array.from(text);
  const edges = [...new Set([0, letters.length, ...marks.flatMap(mark => [mark.start ?? 0, mark.end ?? 0])])].filter(at => at <= letters.length).sort((a, b) => a - b);
  return edges.slice(0, -1).map((start, index) => ({
    start, text: letters.slice(start, edges[index + 1]).join(''), marks: marks.filter(mark => mark.start! <= start && mark.end! > start),
  }));
}

/** A chosen stretch without the spaces around it. */
export function trimmed(text: string, start: number, end: number): { start: number; end: number } | null {
  const letters = Array.from(text);
  while (start < end && /\s/.test(letters[start])) start++;
  while (end > start && /\s/.test(letters[end - 1])) end--;
  return start < end ? { start, end } : null;
}

const between = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));
/** A box from two corners, kept inside the picture. */
export function boxFrom(ax: number, ay: number, bx: number, by: number): Box {
  const [x0, x1] = [between(Math.min(ax, bx), 0, 1), between(Math.max(ax, bx), 0, 1)], [y0, y1] = [between(Math.min(ay, by), 0, 1), between(Math.max(ay, by), 0, 1)];
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}
export function moveBox(box: Box, dx: number, dy: number): Box { return { ...box, x: between(box.x + dx, 0, 1 - box.w), y: between(box.y + dy, 0, 1 - box.h) }; }

export function clock(seconds: number): string {
  const tenths = Math.round(seconds * 10), minutes = Math.floor(tenths / 600);
  return `${minutes}:${String(Math.floor(tenths / 10) % 60).padStart(2, '0')}.${tenths % 10}`;
}

export const slotOf = (labels: string[], label: string) => Math.max(0, labels.indexOf(label)) % 8;

/** Reasons the server gives for leaving a file out, in the person's language. */
const WHY: Record<string, MessageKey> = {
  "This kind of file can't be labeled here. Use text, images, SVG, video or audio.": 'label.why.kind',
  "This file is damaged and can't be read.": 'label.why.damaged',
  'This file is empty.': 'label.why.empty',
  'There is no text in this file.': 'label.why.noText',
  'One of the texts is longer than 20,000 characters. Split it first.': 'label.why.long',
  'A room holds at most 5,000 items. Open another room for the rest.': 'label.why.full',
};
export function whyKey(why: string): MessageKey | null { return WHY[why] ?? (/larger than \d+ MB/.test(why) ? 'label.why.large' : null); }
