/** What a training run measured inside its model (modelanvil/runners/training/inside.py), put in order for drawing. */
export type VerdictCode = 'learning' | 'level' | 'memorizing' | 'worse' | 'unsure' | 'early' | 'no_held_out';
export interface Verdict { code: VerdictCode; step?: number; since?: number; before?: number; now?: number; examples?: number; gain?: number; chance?: number | null; best?: number; best_step?: number }
export interface StartRow {
  kind: 'start'; step: number; layers: string[]; sizes: number[]; watched: { train: number; held: number };
  landscape: 'waiting' | 'measured' | 'no_room' | 'failed'; gradient_examples: number; height_examples: number; heights: 'held_out' | 'trained';
  /** The examples on every map of the run, the last `held` of them kept aside from training. */
  map?: { state: 'waiting' | 'measured' | 'few' | 'short' | 'failed'; examples: string[]; held: number; steps: number[] };
}
export type LayerMeasure = 'gradient' | 'weight' | 'update';
export type LayerRow = { kind: 'layers'; step: number } & Record<LayerMeasure, (number | null)[]>;
export interface TrendRow { kind: 'trend'; step: number; train: number[]; held: number[]; verdict: Verdict }
export interface Look {
  kind: 'look'; step: number; n: number; far: number; z: (number | null)[]; err: (number | null)[]; here: number; own_here: number; own: (number | null)[];
  steep: number; promised: number; agree: number | null; checked: { step: number; trained: number; heights: number | null };
  went: number; went_down: number; went_since: number; took: number; heights: 'held_out' | 'trained'; examples: number; done: boolean;
}
/** The examples as the model sees them (modelanvil/runners/training/example_map.py). `wrong` is the share of word pieces it would guess wrong. */
export interface MapRow {
  kind: 'map'; step: number; x: number[]; y: number[]; links: [number, number][]; wrong: number[]; error: number[]; kept: number;
  hard: { members: number[]; wrong: number; rest: number } | null;
}
export interface ExampleText { text: string; answer: string }
export type InsideRow = StartRow | LayerRow | TrendRow | Look | MapRow;
export interface InsideAnswer { status: string; current_step: number; total_steps: number; cursor: string | null; rows: InsideRow[] }
export interface Inside { start: StartRow | null; layers: LayerRow[]; trend: TrendRow | null; looks: Look[]; maps: MapRow[] }

/** A row can arrive twice, the second time with more in it: the last one counts. */
export function mergeRows(known: InsideRow[], fresh: InsideRow[]): InsideRow[] {
  if (!fresh.length) return known;
  return [...new Map([...known, ...fresh].map(row => [`${row.kind}:${row.step}`, row])).values()].sort((a, b) => a.step - b.step);
}

export function arrange(rows: InsideRow[]): Inside {
  const of = <K extends InsideRow['kind']>(kind: K) => rows.filter((row): row is Extract<InsideRow, { kind: K }> => row.kind === kind);
  return { start: of('start').at(-1) ?? null, layers: of('layers'), trend: of('trend').at(-1) ?? null, looks: of('look'), maps: of('map') };
}

/** How far each point on the way down the gradient is from the model. */
export const distances = (look: Look) => Array.from({ length: look.n }, (_, k) => look.far * (2 * k / (look.n - 1) - 1));

/** The heights straight down the gradient, with how sure each one is. */
export function downhill(look: Look) {
  const middle = (look.n - 1) / 2;
  return distances(look).map((x, j) => ({ x, y: look.z[middle * look.n + j], sure: look.err[middle * look.n + j] }));
}

export type Outcome = 'both' | 'own' | 'nothing' | 'one_group';
/** What following the gradient would win on the examples it comes from (`own`) and on the ones the heights are measured on. */
export function outcome(look: Look): { code: Outcome; own: number; other: number; chance: number } {
  const own = look.own_here - Math.min(look.own_here, ...look.own.slice((look.n + 1) / 2).filter(value => value != null));
  const ahead = downhill(look).filter(point => point.x > 0 && point.y != null);
  const best = ahead.reduce<(typeof ahead)[number] | null>((low, point) => low && low.y! <= point.y! ? low : point, null);
  const other = best ? look.here - best.y! : 0, chance = best?.sure ?? Infinity;
  // The best of several places is lucky more often than one place, so it has to win by more than its own margin.
  const code = look.heights === 'trained' ? 'one_group' : own <= 0 ? 'nothing' : other > 1.4 * chance ? 'both' : 'own';
  return { code, own, other, chance };
}

/** A sheet read at other points than it was measured at, by going straight between the four around them. */
export function resample(z: (number | null)[], n: number, size: number): (number | null)[] {
  if (n === size) return z;
  return Array.from({ length: size * size }, (_, index) => {
    const at = (k: number) => k * (n - 1) / (size - 1);
    const row = at(Math.floor(index / size)), column = at(index % size);
    const i = Math.min(n - 2, Math.floor(row)), j = Math.min(n - 2, Math.floor(column)), a = row - i, b = column - j;
    const corners = [z[i * n + j], z[i * n + j + 1], z[(i + 1) * n + j], z[(i + 1) * n + j + 1]];
    if (corners.some(value => value == null)) return null;
    const [p, q, r, s] = corners as number[];
    return (p * (1 - b) + q * b) * (1 - a) + (r * (1 - b) + s * b) * a;
  });
}

/** Rounded ground through the measured points, `times` as fine: every measured point keeps its height, and only the space between is filled in. */
export function smooth(z: (number | null)[], n: number, times: number): { n: number; z: (number | null)[] } {
  const size = (n - 1) * times + 1;
  const curve = (a: number | null, b: number, c: number, d: number | null, x: number) => {
    const before = a ?? 2 * b - c, after = d ?? 2 * c - b;
    return b + x * (c - before + x * (2 * before - 5 * b + 4 * c - after + x * (3 * (b - c) + after - before))) / 2;
  };
  const read = (i: number, j: number) => i < 0 || j < 0 || i >= n || j >= n ? null : z[i * n + j];
  return { n: size, z: Array.from({ length: size * size }, (_, index) => {
    const row = Math.floor(index / size), column = index % size;
    const i = Math.min(n - 2, Math.floor(row / times)), j = Math.min(n - 2, Math.floor(column / times)), a = row / times - i, b = column / times - j;
    if ([read(i, j), read(i, j + 1), read(i + 1, j), read(i + 1, j + 1)].some(value => value == null)) return a % 1 || b % 1 ? null : read(i + a, j + b);
    const lines = [i - 1, i, i + 1, i + 2].map(line => { const p = read(line, j), q = read(line, j + 1); return p == null || q == null ? null : curve(read(line, j - 1), p, q, read(line, j + 2), b); });
    return curve(lines[0], lines[1]!, lines[2]!, lines[3], a);
  }) };
}

export interface Turn { yaw: number; tilt: number }
/** Where a point of the sheet lands on a flat picture. `x` is down the gradient, `y` across, both -1 to 1; `height` 0 to 1. */
export function project(x: number, y: number, height: number, turn: Turn) {
  const across = x * Math.cos(turn.yaw) - y * Math.sin(turn.yaw), depth = x * Math.sin(turn.yaw) + y * Math.cos(turn.yaw);
  return { x: across, y: depth * Math.sin(turn.tilt) - (height - .5) * Math.cos(turn.tilt), depth };
}

/** Values from many sizes side by side: 0 for the smallest, 1 for the largest, equal steps for equal factors. */
export function logScale(values: (number | null)[]) {
  const sizes = values.filter((value): value is number => value != null && value > 0);
  const low = Math.min(...sizes), high = Math.max(...sizes);
  return { low: sizes.length ? low : 0, high: sizes.length ? high : 0,
    at: (value: number | null) => value == null || value <= 0 ? null : high > low ? Math.log(value / low) / Math.log(high / low) : .5 };
}

/** At most `count` of the rows, evenly spaced, with the newest always among them. */
export function thin<T>(rows: T[], count: number): T[] {
  if (rows.length <= count) return rows;
  return Array.from({ length: count }, (_, k) => rows[Math.round(k * (rows.length - 1) / (count - 1))]);
}

export const average = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);

/** Where every example goes in a picture of `wide` by `tall`, as large as fits, with `room` left at the edges. */
export function placed(map: Pick<MapRow, 'x' | 'y'>, wide: number, tall: number, room: number) {
  const side = (values: number[]) => { const low = Math.min(...values), high = Math.max(...values); return { middle: (low + high) / 2, size: high - low || 1 }; };
  const x = side(map.x), y = side(map.y), scale = Math.min((wide - 2 * room) / x.size, (tall - 2 * room) / y.size);
  return map.x.map((value, k) => ({ x: wide / 2 + (value - x.middle) * scale, y: tall / 2 + (map.y[k] - y.middle) * scale }));
}

/** The examples it gets the most wrong, the worst first. */
export const hardest = (map: MapRow, count: number) =>
  map.wrong.map((wrong, index) => ({ index, wrong, error: map.error[index] })).filter(one => one.wrong > 0)
    .sort((a, b) => b.wrong - a.wrong || b.error - a.error).slice(0, count).map(one => one.index);

/** The examples linked to this one. */
export const linkedTo = (map: MapRow, index: number) => map.links.flatMap(([a, b]) => a === index ? [b] : b === index ? [a] : []);
