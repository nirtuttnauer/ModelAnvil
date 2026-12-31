import { useEffect, useMemo, useRef, useState } from 'react';
import { Disclosure, RecordTable, SegmentedControl } from '../ui';
import { logScale, thin, type LayerMeasure, type LayerRow, type StartRow } from '../../api/inside';
import { digits } from './Landscape';
import { t } from '../../i18n';

const MEASURES: LayerMeasure[] = ['gradient', 'update', 'weight'];
const COLUMNS = 60, ROW = 18, LEFT = 104;
const color = (share: number | null) => share == null ? 'var(--surface-subtle)' : `color-mix(in oklab, var(--chart-3) ${Math.round(8 + 92 * share)}%, var(--surface))`;

export function layerName(name: string) {
  const place = /^layers\.(\d+)$/.exec(name);
  if (place) return t('inside.layer', { number: Number(place[1]) + 1 });
  if (name === 'embed_tokens') return t('inside.layerInput');
  if (name === 'lm_head') return t('inside.layerOutput');
  return name === 'norm' ? t('inside.layerNorm') : name;
}

/** One row per layer, one column per measured step: where the training pulls and what it changes. */
export function LayerMap({ start, rows }: { start: StartRow; rows: LayerRow[] }) {
  const [measure, setMeasure] = useState<LayerMeasure>('gradient');
  const [cell, setCell] = useState<{ layer: number; column: number } | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(640);
  useEffect(() => {
    if (!box.current) return;
    const observer = new ResizeObserver(entries => setWide(Math.max(260, Math.round(entries[0]?.contentRect.width || 640))));
    observer.observe(box.current);
    return () => observer.disconnect();
  }, []);
  const columns = useMemo(() => thin(rows, COLUMNS), [rows]);
  const scale = useMemo(() => logScale(columns.flatMap(row => row[measure])), [columns, measure]);
  const last = rows[rows.length - 1], step = (wide - LEFT) / columns.length, tall = start.layers.length * ROW;
  const told = cell && columns[cell.column] ? { name: layerName(start.layers[cell.layer]), step: columns[cell.column].step, value: columns[cell.column][measure][cell.layer] } : null;
  return <div className="inside-layers" ref={box}>
    <SegmentedControl label={t('inside.layerMeasure')} value={measure} onChange={value => setMeasure(value as LayerMeasure)} options={MEASURES.map(value => ({ value, label: t(`inside.measure.${value}`) }))} />
    <p className="inside-note">{t(`inside.measureHint.${measure}`)}</p>
    <svg className="inside-map" viewBox={`0 0 ${wide} ${tall + 22}`} role="img" aria-label={t('inside.layersLabel', { measure: t(`inside.measure.${measure}`), layers: start.layers.length, from: columns[0].step, to: last.step })} onPointerLeave={() => setCell(null)}>
      {start.layers.map((name, layer) => <g key={name}>
        <text className="inside-layer-name" x={LEFT - 10} y={layer * ROW + ROW / 2} textAnchor="end" dominantBaseline="central">{layerName(name)}</text>
        {columns.map((row, column) => <rect key={row.step} x={LEFT + column * step} y={layer * ROW} width={Math.max(1, step - (step > 6 ? 2 : .5))} height={ROW - 2} rx={step > 6 ? 2 : 0} style={{ fill: color(scale.at(row[measure][layer])) }}
          data-on={cell?.layer === layer && cell.column === column || undefined} onPointerEnter={() => setCell({ layer, column })} />)}
      </g>)}
      <text className="inside-layer-name" x={LEFT} y={tall + 14}>{t('inside.step', { step: columns[0].step })}</text>
      {columns.length > 1 && <text className="inside-layer-name" x={wide} y={tall + 14} textAnchor="end">{t('inside.step', { step: last.step })}</text>}
    </svg>
    <div className="inside-under">
      <p className="inside-read">{told ? `${told.name} · ${t('inside.step', { step: told.step })} · ${told.value == null ? '—' : digits(told.value)}` : t('inside.layersPoint')}</p>
      <p className="inside-key" dir="ltr"><span>{digits(scale.low, 2)}</span><i /><span>{digits(scale.high, 2)}</span></p>
    </div>
    <Disclosure summary={t('inside.layersTable', { step: last.step })} variant="quiet"><div className="table-scroll" tabIndex={0}><RecordTable density="compact">
      <thead><tr><th scope="col">{t('inside.layerColumn')}</th><th scope="col">{t('inside.layerSize')}</th>{MEASURES.map(name => <th key={name} scope="col">{t(`inside.measure.${name}`)}</th>)}</tr></thead>
      <tbody>{start.layers.map((name, layer) => <tr key={name}><td>{layerName(name)}</td><td>{start.sizes[layer].toLocaleString()}</td>{MEASURES.map(key => <td key={key}>{last[key][layer] == null ? '—' : digits(last[key][layer]!)}</td>)}</tr>)}</tbody>
    </RecordTable></div></Disclosure>
  </div>;
}
