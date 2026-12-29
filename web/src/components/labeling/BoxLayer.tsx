import { useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { boxFrom, moveBox, slotOf, type Box, type Mark } from '../../api/labeling';
import { t } from '../../i18n';

type Drag = { kind: 'new' | 'move' | 'size'; index: number; ax: number; ay: number; from?: Box };
const CORNERS = [[0, 0], [1, 0], [0, 1], [1, 1]] as const;
const SMALLEST = 0.004;
export const placed = (box: Box) => ({ insetInlineStart: `${box.x * 100}%`, insetBlockStart: `${box.y * 100}%`, inlineSize: `${box.w * 100}%`, blockSize: `${box.h * 100}%` });

/** Boxes over a picture or a video frame: draw, move, pull a corner, or use the arrow keys on a selected box. */
export function BoxLayer({ marks, labels, label, selected, readOnly, onDraw, onChange, onSelect }: {
  marks: { mark: Mark; index: number }[]; labels: string[]; label: string; selected: number; readOnly?: boolean;
  onDraw: (box: Box) => void; onChange: (index: number, box: Box) => void; onSelect: (index: number) => void;
}) {
  const layer = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null), [draft, setDraft] = useState<Box | null>(null);
  const at = (event: PointerEvent) => {
    const area = layer.current!.getBoundingClientRect();
    return [(event.clientX - area.left) / area.width, (event.clientY - area.top) / area.height] as const;
  };
  function begin(event: PointerEvent, kind: Drag['kind'], index = -1, corner?: readonly [number, number]) {
    if (readOnly || event.button) return;
    event.stopPropagation();
    layer.current!.setPointerCapture(event.pointerId);
    const [x, y] = at(event), from = index >= 0 ? marks.find(one => one.index === index)!.mark as Box : undefined;
    // Pulling a corner keeps the opposite one in place.
    setDrag(corner && from ? { kind, index, from, ax: from.x + (corner[0] ? 0 : from.w), ay: from.y + (corner[1] ? 0 : from.h) } : { kind, index, from, ax: x, ay: y });
    onSelect(index);
  }
  function move(event: PointerEvent) {
    if (!drag) return;
    const [x, y] = at(event);
    setDraft(drag.kind === 'move' ? moveBox(drag.from!, x - drag.ax, y - drag.ay) : boxFrom(drag.ax, drag.ay, x, y));
  }
  function end() {
    if (drag && draft && draft.w > SMALLEST && draft.h > SMALLEST) { if (drag.kind === 'new') onDraw(draft); else onChange(drag.index, draft); }
    setDrag(null); setDraft(null);
  }
  function keys(event: KeyboardEvent, index: number, box: Box) {
    const step = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, number[]>)[event.key];
    if (!step || readOnly) return;
    event.preventDefault(); event.stopPropagation();
    const [dx, dy] = step.map(value => value * 0.01);
    onChange(index, event.shiftKey ? boxFrom(box.x, box.y, Math.max(box.x + 0.01, box.x + box.w + dx), Math.max(box.y + 0.01, box.y + box.h + dy)) : moveBox(box, dx, dy));
  }
  return <div ref={layer} className="label-boxes" data-readonly={readOnly || undefined} dir="ltr"
    onPointerDown={event => begin(event, 'new')} onPointerMove={move} onPointerUp={end} onPointerCancel={() => { setDrag(null); setDraft(null); }}>
    {marks.map(({ mark, index }) => {
      const box = drag?.index === index && draft ? draft : mark as Box;
      return <div key={index} className="label-box" data-slot={slotOf(labels, mark.label)} data-selected={selected === index || undefined} style={placed(box)}
        role={readOnly ? undefined : 'button'} tabIndex={readOnly ? undefined : 0} aria-label={readOnly ? undefined : t('label.boxKeys', { label: mark.label })}
        onFocus={() => onSelect(index)} onKeyDown={event => keys(event, index, box)} onPointerDown={event => begin(event, 'move', index)}>
        <span className="label-box-name">{mark.label}</span>
        {selected === index && !readOnly && CORNERS.map(corner => <span key={corner.join()} className="label-corner" data-corner={corner.join('')}
          onPointerDown={event => begin(event, 'size', index, corner)} />)}
      </div>;
    })}
    {drag?.kind === 'new' && draft && <div className="label-box" data-slot={slotOf(labels, label)} data-selected style={placed(draft)} />}
  </div>;
}
