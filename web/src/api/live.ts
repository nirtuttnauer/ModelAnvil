/**
 * Live teamwork channel: who is here, where their pointer is, and what they just changed.
 *
 * The browser asks the API for a one-minute ticket (an ordinary authenticated
 * call), then opens a WebSocket to /api/v1/live/socket/. Nothing sent here
 * changes data: every change still goes through the API and its role checks.
 */
import { apiRequest } from './client.ts';

export type LivePerson = { user: string; name: string; role: string };
export type LiveCursor = { x: number; y: number };
export type LivePeer = LivePerson & {
  id: string;
  page: string | null;
  title: string | null;
  cursor: LiveCursor | null;
  focus: string | null;
  /** Last pointer move or click, for fading idle cursors. */
  seen: number;
};
export type LiveChange = { resource: string; method: string; actor: { user: string; name: string }; at: string };
export type LiveState = { you: LivePeer | null; peers: Record<string, LivePeer> };
export type LiveStatus = 'connecting' | 'live' | 'reconnecting' | 'off' | 'revoked';

type Incoming =
  | { t: 'welcome'; you: LivePeer; peers: LivePeer[] }
  | { t: 'join'; peer: LivePeer }
  | { t: 'leave'; id: string }
  | { t: 'state'; id: string; page: string | null; title: string | null }
  | { t: 'cursor'; id: string; page: string | null; x: number | null; y: number | null }
  | { t: 'click'; id: string; page: string | null; x: number; y: number }
  | { t: 'focus'; id: string; page: string | null; field: string | null }
  | { t: 'change' } & LiveChange
  | { t: 'pong' };

export const emptyLive: LiveState = { you: null, peers: {} };

/** Fold one message from the channel into the room state. Unknown or stale messages leave it unchanged. */
export function applyLive(state: LiveState, message: Incoming, now = Date.now()): LiveState {
  const update = (id: string, change: Partial<LivePeer>): LiveState => {
    const peer = state.peers[id];
    return peer ? { ...state, peers: { ...state.peers, [id]: { ...peer, ...change } } } : state;
  };
  switch (message.t) {
    case 'welcome':
      return { you: { ...message.you, seen: now }, peers: Object.fromEntries(message.peers.map(peer => [peer.id, { ...peer, seen: now }])) };
    case 'join':
      return { ...state, peers: { ...state.peers, [message.peer.id]: { ...message.peer, seen: now } } };
    case 'leave': {
      if (!state.peers[message.id]) return state;
      const { [message.id]: _gone, ...rest } = state.peers;
      return { ...state, peers: rest };
    }
    case 'state':
      return update(message.id, { page: message.page, title: message.title, cursor: null, focus: null });
    case 'cursor':
      return update(message.id, { cursor: message.x === null || message.y === null ? null : { x: message.x, y: message.y }, seen: now });
    case 'click':
      return update(message.id, { cursor: { x: message.x, y: message.y }, seen: now });
    case 'focus':
      return update(message.id, { focus: message.field });
    default:
      return state;
  }
}

/** One entry per person (a teammate with two tabs open shows once), newest page first. */
export function people(state: LiveState): LivePeer[] {
  const byUser = new Map<string, LivePeer>();
  for (const peer of Object.values(state.peers)) {
    if (state.you && peer.user === state.you.user) continue;
    const known = byUser.get(peer.user);
    if (!known || peer.seen > known.seen) byUser.set(peer.user, peer);
  }
  return [...byUser.values()].sort((a, b) => a.name.localeCompare(b.name));
}

export const LIVE_COLORS = 8;
/** A stable colour slot (0-7) per person, the same on every teammate's screen. */
export function colorSlot(user: string): number {
  let hash = 2166136261;
  for (let i = 0; i < user.length; i++) hash = Math.imul(hash ^ user.charCodeAt(i), 16777619);
  return (hash >>> 0) % LIVE_COLORS;
}

export function initials(name: string): string {
  const parts = name.trim().split(/[\s._-]+/).filter(Boolean);
  if (!parts.length) return '?';
  const letters = parts.length === 1 ? [...parts[0]].slice(0, 2) : [[...parts[0]][0], [...parts[parts.length - 1]][0]];
  return letters.join('').toUpperCase();
}

/** Writes that only support another change (file bytes behind a dataset): they refresh screens but get no note of their own. */
export const SUPPORTING_RESOURCES = new Set(['artifacts', 'uploads', 'upload-sessions', 'files', 'worker-artifacts', 'artifact-grants']);

/** "data-sources" -> "data sources": the channel names what changed by its API collection, never by id. */
export function resourceLabel(resource: string): string {
  return resource.replace(/[-_]+/g, ' ').trim();
}

/**
 * Pointer position as the channel carries it: x as a share of the content width,
 * measured from the start edge (so a Hebrew screen and an English screen agree),
 * y in pixels from the top of the content.
 */
export function toShared(clientX: number, clientY: number, rect: { left: number; right: number; top: number; width: number }, rtl: boolean): LiveCursor | null {
  if (rect.width <= 0) return null;
  const x = (rtl ? rect.right - clientX : clientX - rect.left) / rect.width;
  const y = clientY - rect.top;
  if (x < 0 || x > 1 || y < 0) return null;
  return { x: Math.round(x * 10000) / 10000, y: Math.round(y) };
}

/** Where a teammate's shared position lands in this screen's content box, in pixels from its start edge and top. */
export function fromShared(cursor: LiveCursor, width: number): { inlineStart: number; top: number } {
  return { inlineStart: cursor.x * width, top: cursor.y };
}

/** A name for a form field that means the same thing on every teammate's screen. */
export function fieldKey(element: Element): string | null {
  if (!(element instanceof HTMLElement)) return null;
  if (!element.matches('input, textarea, select, [contenteditable="true"]')) return null;
  const id = element.id;
  // React's generated ids differ between screens; only named ids are shared.
  if (id && !/[:«»]|_r_[0-9a-z]*_|^r[0-9a-z]+$/i.test(id)) return `#${id}`;
  const name = element.getAttribute('name');
  if (name) return `name:${name}`;
  const label = element.getAttribute('aria-label') || (element as HTMLInputElement).labels?.[0]?.textContent?.trim();
  return label ? `label:${label.slice(0, 100)}` : null;
}

export function findField(root: ParentNode, key: string): HTMLElement | null {
  const fields = [...root.querySelectorAll<HTMLElement>('input, textarea, select, [contenteditable="true"]')];
  return fields.find(field => fieldKey(field) === key) ?? null;
}

type Options = {
  token: string;
  onMessage: (message: Incoming) => void;
  onStatus: (status: LiveStatus) => void;
  /** Called with a fresh connection, so the page and pointer can be re-announced. */
  onOpen?: () => void;
};

const BACKOFF = [1000, 2000, 4000, 8000, 15000, 30000];

/** One browser tab's connection to its project's room, reconnecting until stopped. */
export class LiveConnection {
  private socket: WebSocket | null = null;
  private attempt = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private stopped = false;
  private controller = new AbortController();
  private readonly options: Options;

  constructor(options: Options) { this.options = options; }

  start() { void this.connect(); }

  stop() {
    this.stopped = true;
    this.controller.abort();
    if (this.timer) clearTimeout(this.timer);
    this.socket?.close(1000);
    this.socket = null;
  }

  send(message: Record<string, unknown>) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(message));
  }

  private retry() {
    if (this.stopped) return;
    this.options.onStatus('reconnecting');
    const wait = BACKOFF[Math.min(this.attempt, BACKOFF.length - 1)];
    this.attempt += 1;
    this.timer = setTimeout(() => void this.connect(), wait + Math.random() * 300);
  }

  private async connect() {
    if (this.stopped) return;
    let ticket: { enabled: boolean; ticket?: string; path?: string };
    try {
      ticket = await apiRequest('/api/v1/live/ticket/', this.options.token, { method: 'POST', signal: this.controller.signal });
    } catch (error) {
      if (this.stopped || (error instanceof DOMException && error.name === 'AbortError')) return;
      this.retry();
      return;
    }
    if (this.stopped) return;
    if (!ticket.enabled || !ticket.ticket || !ticket.path?.startsWith('/api/v1/live/')) { this.options.onStatus('off'); return; }
    const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${scheme}//${window.location.host}${ticket.path}?ticket=${encodeURIComponent(ticket.ticket)}`);
    this.socket = socket;
    socket.onmessage = event => {
      let message: Incoming;
      try { message = JSON.parse(String(event.data)); } catch { return; }
      if (message.t === 'welcome') { this.attempt = 0; this.options.onStatus('live'); this.options.onOpen?.(); }
      this.options.onMessage(message);
    };
    socket.onclose = event => {
      if (this.socket !== socket) return;
      this.socket = null;
      if (this.stopped) return;
      if (event.code === 4403) { this.options.onStatus('revoked'); return; }
      this.retry();
    };
  }
}
