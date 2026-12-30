import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { Button } from '../ui';
import { project, resample, smooth, type Look, type Turn } from '../../api/inside';
import { getLocale, t } from '../../i18n';

const SIDE: Turn = { yaw: .55, tilt: .62 }, ABOVE: Turn = { yaw: 0, tilt: Math.PI / 2 };
const MORPH_MS = 450;
type Rgb = [number, number, number];
type Sheet = { n: number; z: (number | null)[]; low: number; high: number; here: number };

const still = () => !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
const mix = (a: Rgb, b: Rgb, share: number) => `rgb(${a.map((value, k) => Math.round(value + (b[k] - value) * share)).join(' ')})`;

function sheetOf(look: Look): Sheet {
  const known = look.z.filter((value): value is number => value != null);
  return { n: look.n, z: look.z, low: Math.min(look.here, ...known), high: Math.max(look.here, ...known), here: look.here };
}

function between(from: Sheet, to: Sheet, share: number): Sheet {
  if (share >= 1) return to;
  const old = resample(from.z, from.n, to.n), go = (a: number, b: number) => a + (b - a) * share;
  return { n: to.n, low: go(from.low, to.low), high: go(from.high, to.high), here: go(from.here, to.here),
    z: to.z.map((value, k) => value == null || old[k] == null ? value : go(old[k]!, value)) };
}

export const digits = (value: number, count = 3) => value.toLocaleString(getLocale(), { maximumSignificantDigits: count });

/** The error around the model, as ground to look at: drag to turn it, point at a place to read it. */
export function Landscape({ look }: { look: Look }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [turn, setTurn] = useState(SIDE);
  const [width, setWidth] = useState(0);
  const [theme, setTheme] = useState(0);
  const [point, setPoint] = useState<number | null>(null);
  const drawn = useRef<Sheet | null>(null);
  const places = useRef<{ x: number; y: number; index: number }[]>([]);
  const drag = useRef<{ x: number; y: number; turn: Turn } | null>(null);
  const height = Math.round(Math.max(260, Math.min(440, width * .6)));
  const above = turn.tilt > 1.4;

  useEffect(() => {
    const box = canvas.current?.parentElement;
    if (!box) return;
    const size = new ResizeObserver(entries => setWidth(Math.round(entries[0]?.contentRect.width ?? 0)));
    size.observe(box);
    const colors = new MutationObserver(() => setTheme(value => value + 1));
    colors.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => { size.disconnect(); colors.disconnect(); };
  }, []);

  useEffect(() => {
    const target = canvas.current, ctx = target?.getContext('2d');
    if (!target || !ctx || !width) return;
    const ratio = window.devicePixelRatio || 1;
    target.width = width * ratio; target.height = height * ratio;
    const style = getComputedStyle(target);
    const rgb = (name: string): Rgb => {
      ctx.fillStyle = '#000'; ctx.fillStyle = style.getPropertyValue(name).trim();
      const hex = String(ctx.fillStyle);
      return [1, 3, 5].map(k => parseInt(hex.slice(k, k + 2), 16)) as Rgb;
    };
    const ground = rgb('--chart-3'), surface = rgb('--surface'), ink = rgb('--text'), arrow = rgb('--chart-1');
    // As large as the whole box fits, with room for the words around it.
    const box = [-1, 1].flatMap(x => [-1, 1].flatMap(y => [0, 1].map(h => project(x, y, h, turn))));
    const [left, right, top, bottom] = [Math.min(...box.map(p => p.x)), Math.max(...box.map(p => p.x)), Math.min(...box.map(p => p.y)), Math.max(...box.map(p => p.y))];
    const scale = Math.min((width - 24) / (right - left), (height - 44) / (bottom - top));
    const to = (x: number, y: number, h: number) => { const p = project(x, y, h, turn); return { x: width / 2 + (p.x - (left + right) / 2) * scale, y: 8 + (p.y - top) * scale, depth: p.depth }; };

    const draw = (sheet: Sheet) => {
      const { n, z, low } = sheet, tall = Math.max(sheet.high - low, 1e-12), side = (k: number) => 2 * k / (n - 1) - 1;
      const h = (value: number) => (value - low) / tall;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.lineJoin = 'round';
      // The frame the sheet will fill, so that half a sheet already has its place.
      ctx.strokeStyle = mix(surface, ink, .18); ctx.lineWidth = 1; ctx.beginPath();
      [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([x, y], k) => { const p = to(x, y, 0); if (k) ctx.lineTo(p.x, p.y); else ctx.moveTo(p.x, p.y); });
      ctx.closePath(); ctx.stroke();
      const fine = smooth(z, n, Math.max(1, Math.round(28 / (n - 1)))), m = fine.n, along = (k: number) => 2 * k / (m - 1) - 1;
      const faces: { depth: number; height: number; corners: { x: number; y: number }[] }[] = [];
      for (let i = 0; i < m - 1; i++) for (let j = 0; j < m - 1; j++) {
        const cells = [[i, j], [i, j + 1], [i + 1, j + 1], [i + 1, j]], values = cells.map(([a, b]) => fine.z[a * m + b]);
        if (values.some(value => value == null)) continue;
        const corners = cells.map(([a, b], k) => to(along(b), along(a), h(values[k]!)));
        faces.push({ corners, depth: corners.reduce((sum, c) => sum + c.depth, 0), height: h((values as number[]).reduce((sum, value) => sum + value, 0) / 4) });
      }
      for (const face of faces.sort((a, b) => a.depth - b.depth)) {
        ctx.beginPath();
        face.corners.forEach((c, k) => k ? ctx.lineTo(c.x, c.y) : ctx.moveTo(c.x, c.y));
        ctx.closePath();
        const color = mix(surface, ground, .14 + .86 * Math.max(0, Math.min(1, face.height)));
        ctx.fillStyle = ctx.strokeStyle = color; ctx.fill(); ctx.lineWidth = .8; ctx.stroke();
      }
      places.current = z.flatMap((value, index) => value == null ? [] : [{ ...to(side(index % n), side(Math.floor(index / n)), h(value)), index }]);
      ctx.fillStyle = mix(ground, ink, .45);
      for (const place of places.current) { ctx.beginPath(); ctx.arc(place.x, place.y, 1.7, 0, 7); ctx.fill(); }

      const label = (text: string, x: number, y: number, strong = true) => {
        ctx.font = `${strong ? 600 : 400} ${style.getPropertyValue('--type-12') || '12px'} ${style.fontFamily}`;
        const half = ctx.measureText(text).width / 2, left = Math.max(half + 4, Math.min(width - half - 4, x));
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.lineWidth = 4;
        ctx.strokeStyle = mix(surface, surface, 0); ctx.strokeText(text, left, y);
        ctx.fillStyle = mix(surface, ink, strong ? 1 : .72); ctx.fillText(text, left, y);
      };
      const home = to(0, 0, h(sheet.here));
      // The slope the gradient promises here, drawn as far as it stays inside the picture.
      const fall = look.promised * look.far / tall, reach = Math.min(.8, Math.max(.25, fall > 0 ? h(sheet.here) / fall : .8));
      const tip = to(reach, 0, h(sheet.here) - fall * reach), angle = Math.atan2(tip.y - home.y, tip.x - home.x);
      for (const [color, line] of [[surface, 7], [arrow, 3.5]] as [Rgb, number][]) {
        ctx.strokeStyle = ctx.fillStyle = mix(color, color, 0); ctx.lineWidth = line; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(home.x, home.y); ctx.lineTo(tip.x - 8 * Math.cos(angle), tip.y - 8 * Math.sin(angle)); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(tip.x, tip.y);
        for (const lean of [2.6, -2.6]) ctx.lineTo(tip.x + 14 * Math.cos(angle + lean), tip.y + 14 * Math.sin(angle + lean));
        ctx.closePath(); if (color === surface) { ctx.lineWidth = 4; ctx.stroke(); } ctx.fill();
      }
      ctx.beginPath(); ctx.arc(home.x, home.y, 6, 0, 7); ctx.fillStyle = mix(ink, ink, 0); ctx.fill(); ctx.strokeStyle = mix(surface, surface, 0); ctx.lineWidth = 2; ctx.stroke();
      const down = tip.y >= home.y - 4;
      label(t('inside.model'), home.x, home.y + (down ? -18 : 18));
      label(t('inside.gradient'), tip.x, tip.y + (down ? 18 : -18));
    };

    const next = sheetOf(look), from = drawn.current;
    const change = from && (from.n !== next.n || from.z !== next.z);
    if (!change || !look.done || still()) { draw(next); drawn.current = next; return; }
    let frame = 0; const began = performance.now();
    const tick = (now: number) => {
      const share = Math.min(1, Math.max(0, (now - began) / MORPH_MS)), sheet = between(from, next, share * share * (3 - 2 * share));
      draw(sheet); drawn.current = sheet;
      if (share < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [look, turn, width, height, theme]);

  const nearest = (event: PointerEvent) => {
    const box = event.currentTarget.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
    const best = places.current.reduce<{ index: number; away: number } | null>((low, p) => { const away = Math.hypot(p.x - x, p.y - y); return !low || away < low.away ? { index: p.index, away } : low; }, null);
    setPoint(best && best.away < 28 ? best.index : null);
  };
  const move = (event: PointerEvent) => {
    if (!drag.current) return nearest(event);
    const { x, y, turn: was } = drag.current;
    setPoint(null);
    setTurn({ yaw: was.yaw - (event.clientX - x) / 160, tilt: Math.max(.2, Math.min(Math.PI / 2, was.tilt + (event.clientY - y) / 200)) });
  };
  const value = point == null ? null : look.z[point], sure = point == null ? null : look.err[point];
  const known = look.z.filter((v): v is number => v != null);
  return <div className="inside-landscape">
    <div className="inside-canvas"><canvas ref={canvas} role="img" style={{ height }}
      aria-label={t('inside.landscapeLabel', { here: digits(look.here), low: digits(Math.min(...known, look.here)), high: digits(Math.max(...known, look.here)) })}
      onPointerDown={event => { event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, y: event.clientY, turn }; }}
      onPointerMove={move} onPointerUp={event => { const moved = drag.current && Math.hypot(event.clientX - drag.current.x, event.clientY - drag.current.y) > 4; drag.current = null; if (!moved) nearest(event); }}
      onPointerCancel={() => { drag.current = null; }} onPointerLeave={() => setPoint(null)} /></div>
    <div className="inside-under">
      <p className="inside-read" aria-live="off">{value != null
        ? point === (look.n ** 2 - 1) / 2 ? t('inside.placeModel', { value: digits(value) }) : t(value < look.here ? 'inside.placeLower' : 'inside.placeHigher', { value: digits(value), gap: digits(Math.abs(value - look.here)), sure: sure == null ? '—' : digits(sure, 2) })
        : !look.done ? t('inside.measuring', { done: known.length, total: look.z.length })
        : t('inside.scale', { low: digits(Math.min(...known, look.here)), high: digits(Math.max(...known, look.here)) })}</p>
      <div data-ui="actions">
        <Button type="button" size="sm" variant="quiet" onClick={() => setTurn(now => ({ ...now, yaw: now.yaw + Math.PI / 6 }))}>{t('inside.turn')}</Button>
        <Button type="button" size="sm" variant="quiet" onClick={() => setTurn(above ? SIDE : ABOVE)}>{t(above ? 'inside.fromSide' : 'inside.fromAbove')}</Button>
      </div>
    </div>
  </div>;
}
