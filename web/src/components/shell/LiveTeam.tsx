import React from 'react';
import { createPortal } from 'react-dom';
import { ArrowUpRight, X } from 'lucide-react';
import {
  LiveConnection, SUPPORTING_RESOURCES, applyLive, colorSlot, emptyLive, fieldKey, findField, fromShared, initials, people, resourceLabel, toShared,
  type LiveChange, type LivePeer, type LiveState, type LiveStatus,
} from '../../api/live';
import { t, type MessageKey } from '../../i18n';
import { Button } from '../ui';
import './live-team.css';

const CONTENT_ID = 'workspace-content';
const CURSOR_IDLE_MS = 30_000;
const SEND_EVERY_MS = 40;
const REFRESH_DEBOUNCE_MS = 500;

type Click = { key: number; id: string; x: number; y: number };
type Toast = LiveChange & { key: number; waiting: boolean };
type Action = Parameters<typeof applyLive>[1] | { t: 'reset' };

function reducer(state: LiveState, action: Action): LiveState {
  return action.t === 'reset' ? emptyLive : applyLive(state, action);
}

/** The view a teammate is on: the hash without query text, e.g. "datasets" or "runs/training/<id>". */
function currentView(): string {
  return window.location.hash.replace(/^#/, '').split('?')[0].slice(0, 80) || 'overview';
}

function content(): HTMLElement | null {
  return document.getElementById(CONTENT_ID);
}

function rtl(): boolean {
  return document.documentElement.dir === 'rtl';
}

function editing(): boolean {
  const active = document.activeElement;
  return !!active && !!content()?.contains(active) && active.matches('input:not([type=checkbox]):not([type=radio]):not([type=button]):not([type=submit]), textarea, select, [contenteditable="true"]');
}

export type LiveTeam = {
  state: LiveState;
  status: LiveStatus;
  view: string;
  clicks: Click[];
  toasts: Toast[];
  dismiss: (key: number) => void;
};

/**
 * Join the active project's live room: announce this screen's view, pointer,
 * clicks and focused field, and hear the same from teammates. `onRemoteChange`
 * runs (debounced, and held while you type) when a teammate's change lands.
 */
export function useLiveTeam({ token, projectId, title, enabled, onRemoteChange }: {
  token: string; projectId: string | null; title: string; enabled: boolean; onRemoteChange: () => void;
}): LiveTeam {
  const [state, dispatch] = React.useReducer(reducer, emptyLive);
  const [status, setStatus] = React.useState<LiveStatus>('connecting');
  const [view, setView] = React.useState(currentView);
  const [clicks, setClicks] = React.useState<Click[]>([]);
  const [toasts, setToasts] = React.useState<Toast[]>([]);
  const connection = React.useRef<LiveConnection | null>(null);
  const announced = React.useRef({ page: view, title });
  const refresh = React.useRef(onRemoteChange);
  refresh.current = onRemoteChange;
  const counter = React.useRef(0);
  const pending = React.useRef<ReturnType<typeof setTimeout> | null>(null);
  const held = React.useRef(false);

  React.useEffect(() => {
    const onHash = () => setView(currentView());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const flush = React.useCallback(() => {
    if (editing()) { held.current = true; setToasts(list => list.map(toast => ({ ...toast, waiting: true }))); return; }
    held.current = false;
    setToasts(list => list.map(toast => ({ ...toast, waiting: false })));
    refresh.current();
  }, []);

  React.useEffect(() => {
    const onFocusOut = () => setTimeout(() => { if (held.current && !editing()) flush(); }, 0);
    document.addEventListener('focusout', onFocusOut);
    return () => document.removeEventListener('focusout', onFocusOut);
  }, [flush]);

  React.useEffect(() => {
    if (!enabled || !token || !projectId) return;
    setStatus('connecting');
    const live = new LiveConnection({
      token,
      onStatus: setStatus,
      onOpen: () => live.send({ t: 'state', ...announced.current }),
      onMessage: message => {
        if (message.t === 'click') {
          const key = ++counter.current;
          setClicks(list => [...list.slice(-8), { key, id: message.id, x: message.x, y: message.y }]);
          setTimeout(() => setClicks(list => list.filter(click => click.key !== key)), 900);
        } else if (message.t === 'change') {
          if (!SUPPORTING_RESOURCES.has(message.resource)) {
            const key = ++counter.current;
            // One note per teammate: their latest change replaces the earlier one.
            setToasts(list => [...list.filter(toast => toast.actor.user !== message.actor.user).slice(-2),
              { resource: message.resource, method: message.method, actor: message.actor, at: message.at, key, waiting: false }]);
            setTimeout(() => setToasts(list => list.filter(toast => toast.key !== key)), 6000);
          }
          if (pending.current) clearTimeout(pending.current);
          pending.current = setTimeout(flush, REFRESH_DEBOUNCE_MS);
        }
        dispatch(message);
      },
    });
    connection.current = live;
    live.start();
    return () => {
      live.stop();
      connection.current = null;
      if (pending.current) clearTimeout(pending.current);
      dispatch({ t: 'reset' });
      setStatus('connecting');
    };
  }, [token, projectId, enabled, flush]);

  React.useEffect(() => {
    announced.current = { page: view, title };
    connection.current?.send({ t: 'state', page: view, title });
  }, [view, title]);

  // Share this screen's pointer, clicks and focused field.
  React.useEffect(() => {
    if (!enabled) return;
    let last = 0, queued: ReturnType<typeof setTimeout> | null = null, latest: { x: number; y: number } | null = null, outside = true;
    const send = () => {
      queued = null; last = performance.now();
      connection.current?.send(latest ? { t: 'cursor', ...latest } : { t: 'cursor', x: null, y: null });
    };
    const locate = (event: PointerEvent) => {
      const element = content();
      return element ? toShared(event.clientX, event.clientY, element.getBoundingClientRect(), rtl()) : null;
    };
    const onMove = (event: PointerEvent) => {
      latest = locate(event);
      if (!latest && outside) return;
      outside = !latest;
      const wait = SEND_EVERY_MS - (performance.now() - last);
      if (wait <= 0) send(); else if (!queued) queued = setTimeout(send, wait);
    };
    const onLeave = () => { latest = null; outside = true; send(); };
    const onDown = (event: PointerEvent) => {
      const at = locate(event);
      if (at) connection.current?.send({ t: 'click', ...at });
    };
    const onFocus = (event: FocusEvent) => {
      const target = event.target as Element | null;
      const key = target && content()?.contains(target) ? fieldKey(target) : null;
      connection.current?.send({ t: 'focus', field: key });
    };
    const onBlur = () => setTimeout(() => { if (!editing()) connection.current?.send({ t: 'focus', field: null }); }, 0);
    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerdown', onDown, { passive: true });
    document.documentElement.addEventListener('pointerleave', onLeave);
    document.addEventListener('focusin', onFocus);
    document.addEventListener('focusout', onBlur);
    return () => {
      if (queued) clearTimeout(queued);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerdown', onDown);
      document.documentElement.removeEventListener('pointerleave', onLeave);
      document.removeEventListener('focusin', onFocus);
      document.removeEventListener('focusout', onBlur);
    };
  }, [enabled]);

  const dismiss = React.useCallback((key: number) => setToasts(list => list.filter(toast => toast.key !== key)), []);
  return { state, status, view, clicks, toasts, dismiss };
}

const NAMED_THINGS = new Set(['datasets', 'data-sources', 'models', 'model-versions', 'training-runs', 'evaluation-runs', 'projects', 'memberships', 'budget-policies', 'recipes', 'serving-endpoints']);
function thingLabel(resource: string): string {
  return NAMED_THINGS.has(resource) ? t(`live.thing.${resource}` as MessageKey) : resourceLabel(resource);
}

function roleLabel(role: string): string {
  return ['owner', 'admin', 'manager', 'engineer', 'reviewer', 'viewer'].includes(role) ? t(`live.role.${role}` as MessageKey) : role;
}

export function LiveAvatar({ peer, size = 'md' }: { peer: Pick<LivePeer, 'user' | 'name'>; size?: 'sm' | 'md' }) {
  // Initials are drawn by CSS from data-initials, so they never compete with the control's spoken name.
  return <span className="live-avatar" data-size={size} data-slot={colorSlot(peer.user)} data-initials={initials(peer.name)} aria-hidden="true" />;
}

/** Header control: the avatars of everyone in this project right now, and where each one is. */
export function LivePresence({ live, onNavigate }: { live: LiveTeam; onNavigate: (view: string) => void }) {
  const ref = React.useRef<HTMLDetailsElement>(null);
  const others = people(live.state);
  const you = live.state.you;
  React.useEffect(() => {
    const element = ref.current; if (!element) return;
    const onPointer = (event: Event) => { if (element.open && !element.contains(event.target as Node)) element.open = false; };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && element.open) { event.preventDefault(); element.open = false; element.querySelector('summary')?.focus(); }
    };
    document.addEventListener('click', onPointer); document.addEventListener('keydown', onKey);
    return () => { document.removeEventListener('click', onPointer); document.removeEventListener('keydown', onKey); };
  }, [!!you, live.status]);
  if (live.status === 'off' || !you) return null;
  const shown = others.slice(0, 3);
  const label = t('live.presence', { count: others.length });
  const statusKey = `live.status.${live.status}` as MessageKey;
  return <details ref={ref} className="live-presence" data-ui="menu" data-status={live.status}>
    <summary className="live-presence-trigger" aria-label={label} title={label}>
      <span className="live-stack">
        {shown.map(peer => <LiveAvatar key={peer.user} peer={peer} size="sm" />)}
        {others.length > shown.length && <span className="live-avatar live-more" data-size="sm" data-initials={`+${others.length - shown.length}`} aria-hidden="true" />}
        {!others.length && <LiveAvatar peer={you} size="sm" />}
      </span>
      <span className="live-pulse" aria-hidden="true" />
    </summary>
    <div data-ui="menu-panel" className="live-panel">
      <p className="live-panel-title">{t('live.here')}</p>
      <ul className="live-people">
        <li><LiveAvatar peer={you} /><span className="live-person"><strong>{t('live.you', { name: you.name })}</strong><small>{roleLabel(you.role)}</small></span></li>
        {others.map(peer => {
          const here = peer.page === live.view;
          const safe = !!peer.page && /^[\w\-/]+$/.test(peer.page);
          return <li key={peer.user}>
            <LiveAvatar peer={peer} />
            <span className="live-person">
              <strong>{peer.name}</strong>
              <small>{roleLabel(peer.role)}{peer.role === 'viewer' ? ` · ${t('live.viewOnly')}` : ''}</small>
              <small className="live-where">{here ? t('live.samePage') : peer.title ? t('live.on', { page: peer.title }) : ''}</small>
            </span>
            {!here && safe && <Button type="button" className="live-go" variant="quiet" size="sm" icon
              aria-label={`${t('live.goTo')}: ${peer.name}`} title={t('live.goTo')}
              onClick={() => { if (ref.current) ref.current.open = false; onNavigate(peer.page!); }}><ArrowUpRight size={16} aria-hidden="true" /></Button>}
          </li>;
        })}
      </ul>
      {!others.length && <p className="live-empty">{t('live.onlyYou')}</p>}
      <p className="live-status" role="status"><span className="live-dot" aria-hidden="true" />{t(statusKey)}</p>
    </div>
  </details>;
}

/**
 * Teammates' cursors, clicks and "is editing" outlines, drawn over the page they
 * share with you. Rendered into the page content so positions scroll with it.
 */
export function LiveCanvas({ live }: { live: LiveTeam }) {
  const [host, setHost] = React.useState<HTMLElement | null>(null);
  const [width, setWidth] = React.useState(0);
  const [, setTick] = React.useState(0);
  React.useEffect(() => { setHost(content()); }, [live.view]);
  React.useEffect(() => {
    if (!host) return;
    const observer = new ResizeObserver(() => setWidth(host.clientWidth));
    observer.observe(host); setWidth(host.clientWidth);
    return () => observer.disconnect();
  }, [host]);
  const here = Object.values(live.state.peers).filter(peer => peer.page === live.view);
  const editors = here.filter(peer => peer.focus);
  // Field outlines follow layout changes; idle cursors fade.
  React.useEffect(() => {
    const timer = setInterval(() => setTick(value => value + 1), editors.length ? 250 : 5000);
    return () => clearInterval(timer);
  }, [editors.length]);
  if (!host || live.status !== 'live') return null;
  const now = Date.now();
  const start = rtl() ? 'right' : 'left';
  const box = host.getBoundingClientRect();
  return createPortal(<div className="live-canvas" aria-hidden="true">
    {editors.map(peer => {
      const field = findField(host, peer.focus!);
      if (!field) return null;
      const rect = field.getBoundingClientRect();
      if (!rect.width) return null;
      const inline = rtl() ? box.right - rect.right : rect.left - box.left;
      return <div key={`f-${peer.id}`} className="live-field" data-slot={colorSlot(peer.user)}
        style={{ [start]: inline - 3, top: rect.top - box.top - 3, width: rect.width + 6, height: rect.height + 6 }}>
        <span className="live-tag">{t('live.editing', { name: peer.name })}</span>
      </div>;
    })}
    {here.filter(peer => peer.cursor && now - peer.seen < CURSOR_IDLE_MS).map(peer => {
      const at = fromShared(peer.cursor!, width);
      return <div key={peer.id} className="live-cursor" data-slot={colorSlot(peer.user)} data-idle={now - peer.seen > 8000 || undefined}
        style={{ [start]: 0, top: 0, transform: `translate(${rtl() ? -at.inlineStart : at.inlineStart}px, ${at.top}px)` }}>
        <svg width="18" height="20" viewBox="0 0 18 20"><path d="M1.5 1.5 L16 9.2 L9.4 10.6 L6.3 17.6 Z" /></svg>
        <span className="live-tag">{peer.name}</span>
      </div>;
    })}
    {live.clicks.filter(click => live.state.peers[click.id]?.page === live.view).map(click => {
      const peer = live.state.peers[click.id];
      const at = fromShared(click, width);
      return <span key={click.key} className="live-click" data-slot={colorSlot(peer.user)} style={{ [start]: at.inlineStart, top: at.top }} />;
    })}
  </div>, host);
}

/** Small notes when a teammate changes something; the open screen refreshes itself. */
export function LiveChanges({ live }: { live: LiveTeam }) {
  if (!live.toasts.length) return null;
  return <div className="live-toasts" role="status" aria-live="polite">
    {live.toasts.map(toast => {
      const key = toast.method === 'POST' ? 'live.added' : toast.method === 'DELETE' ? 'live.removed' : 'live.updated';
      return <div key={toast.key} className="live-toast">
        <LiveAvatar peer={toast.actor} size="sm" />
        <p><strong>{t(key, { name: toast.actor.name, thing: thingLabel(toast.resource) })}</strong>
          <small>{toast.waiting ? t('live.waiting') : t('live.refreshed')}</small></p>
        <Button type="button" variant="quiet" size="sm" icon aria-label={t('live.dismiss')} onClick={() => live.dismiss(toast.key)}><X size={14} aria-hidden="true" /></Button>
      </div>;
    })}
  </div>;
}
