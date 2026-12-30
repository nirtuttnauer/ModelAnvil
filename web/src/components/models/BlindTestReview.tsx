import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { Check, PenLine, Plus, Trash2, Undo2 } from 'lucide-react';
import { Badge, Button, Disclosure, MultilineControl, Notice, Select, announce } from '../ui';
import { errorMessage } from '../../api/client';
import {
  DECISIVE_CASES, addTestCase, caseNumber, changeTestCase, checkedCases, neighbour, putBackTestCase, removeTestCase,
  type BuildCase, type BuildDetail,
} from '../../api/model-builds';
import { t } from '../../i18n';
import './blind-test-review.css';

type Draft = { input: string; expected: string };
const NEW = 'new';
const same = (a: Draft, b: Draft) => a.input.trim() === b.input.trim() && a.expected.trim() === b.expected.trim();

/**
 * Every case of a blind test that waits for approval: keep, correct, remove or add. Each change is saved on its own as it
 * is made; one that is not saved stays open and says so. The list is one tab stop: arrow keys move between cases, and
 * K, E and Delete act on the one in focus.
 */
export function BlindTestReview({ token, build, onChange, onUnsaved }: {
  token: string; build: BuildDetail; onChange(build: BuildDetail): void; onUnsaved?(unsaved: boolean): void;
}) {
  const cases = build.test_cases, removed = build.removed_cases ?? [];
  const sorting = build.spec.task === 'classification' || build.spec.task === 'guardrail';
  const labels = sorting ? build.spec.labels : [];
  const [label, setLabel] = useState('');
  const [open, setOpen] = useState(false);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [saving, setSaving] = useState<Record<string, boolean>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [current, setCurrent] = useState('');
  const list = useRef<HTMLOListElement>(null);
  const addButton = useRef<HTMLButtonElement>(null);
  const queue = useRef<Promise<unknown>>(Promise.resolve());

  const shown = useMemo(() => cases.filter(item => drafts[item.id] || errors[item.id] || ((!label || item.expected === label) && (!open || !item.checked))),
    [cases, drafts, errors, label, open]);
  const active = shown.some(item => item.id === current) ? current : shown[0]?.id ?? '';
  const checked = checkedCases(cases);

  const saved = (id: string): Draft => { const item = cases.find(other => other.id === id); return { input: item?.input ?? '', expected: item?.expected ?? '' }; };
  const unsaved = Object.entries(drafts).some(([id, draft]) => !same(draft, id === NEW ? { input: '', expected: '' } : saved(id)));
  useEffect(() => { onUnsaved?.(unsaved); }, [unsaved, onUnsaved]);
  useEffect(() => {
    if (!unsaved) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [unsaved]);

  const without = <T,>(all: Record<string, T>, id: string) => { const next = { ...all }; delete next[id]; return next; };
  /** Focus a case at once, so keys typed quickly land on it. One that is being redrawn, or has left the list, waits for the next frame. */
  const focusCase = (id: string) => {
    const find = () => list.current?.querySelector<HTMLElement>(`[data-case="${id}"]:not([data-editing])`);
    setCurrent(id);
    const row = find();
    if (row) row.focus(); else requestAnimationFrame(() => (find() ?? list.current?.querySelector<HTMLElement>('[data-case][tabindex="0"]') ?? addButton.current)?.focus());
  };

  /** Send one change. Changes go one after another, so an older answer never replaces a newer one. */
  async function send(id: string, action: () => Promise<BuildDetail>, done: string): Promise<boolean> {
    setSaving(all => ({ ...all, [id]: true })); setErrors(all => without(all, id));
    const turn = queue.current.then(action);
    queue.current = turn.catch(() => undefined);
    try { onChange(await turn); announce(done); return true; }
    catch (error) { setErrors(all => ({ ...all, [id]: errorMessage(error).replace(/^Validation failed\. /, '') })); return false; }
    finally { setSaving(all => without(all, id)); }
  }

  const uncheck = (item: BuildCase) => send(item.id, () => changeTestCase(token, build.build_id, item.id, { checked: false }), t('blind.nowUnchecked', { number: caseNumber(item) }));

  async function keep(item: BuildCase) {
    const next = neighbour(shown, item.id, 1);
    if (next) focusCase(next);
    if (item.checked) return;
    await send(item.id, () => changeTestCase(token, build.build_id, item.id, { checked: true }), t('blind.nowChecked', { number: caseNumber(item) }));
  }

  async function take(item: BuildCase) {
    const next = neighbour(shown, item.id, 1) || neighbour(shown, item.id, -1);
    if (await send(item.id, () => removeTestCase(token, build.build_id, item.id), t('blind.nowRemoved', { number: caseNumber(item) }))) {
      setDrafts(all => without(all, item.id));
      if (next) focusCase(next); else addButton.current?.focus();
    }
  }

  const edit = (item: BuildCase) => { setCurrent(item.id); setDrafts(all => ({ ...all, [item.id]: all[item.id] ?? { input: item.input, expected: item.expected } })); };

  function close(id: string) {
    setDrafts(all => without(all, id)); setErrors(all => without(all, id));
    if (id === NEW) requestAnimationFrame(() => addButton.current?.focus()); else focusCase(id);
  }

  async function save(id: string, item?: BuildCase) {
    const draft = drafts[id];
    if (item && same(draft, item)) { close(id); return; }
    const change = item ? { ...(draft.input.trim() !== item.input ? { input: draft.input } : {}), ...(draft.expected !== item.expected ? { expected: draft.expected } : {}) } : null;
    if (await send(id, () => change ? changeTestCase(token, build.build_id, id, change) : addTestCase(token, build.build_id, draft.input, draft.expected),
      item ? t('blind.nowSaved', { number: caseNumber(item) }) : t('blind.nowAdded'))) close(id);
  }

  function onKey(event: KeyboardEvent<HTMLLIElement>, item: BuildCase) {
    if (event.target !== event.currentTarget || event.ctrlKey || event.metaKey || event.altKey) return;
    const moves: Record<string, () => string | undefined> = { ArrowDown: () => neighbour(shown, item.id, 1), ArrowUp: () => neighbour(shown, item.id, -1),
      Home: () => shown[0]?.id, End: () => shown[shown.length - 1]?.id };
    const acts: Record<string, () => void> = { k: () => void keep(item), Enter: () => void keep(item), e: () => edit(item), Delete: () => void take(item), Backspace: () => void take(item) };
    const move = moves[event.key], act = acts[event.key.length === 1 ? event.key.toLowerCase() : event.key];
    if (!move && !act) return;
    event.preventDefault();
    if (move) { const id = move(); if (id) focusCase(id); } else if (!drafts[item.id] && !saving[item.id]) act();
  }

  const editor = (id: string, item?: BuildCase) => <CaseEditor draft={drafts[id]} labels={labels} json={build.spec.metric === 'json_match'} saving={!!saving[id]} error={errors[id]}
    dirty={!same(drafts[id], item ?? { input: '', expected: '' })} title={item ? t('blind.editTitle', { number: caseNumber(item) }) : t('blind.addTitle')}
    onDraft={draft => setDrafts(all => ({ ...all, [id]: draft }))} onSave={() => void save(id, item)} onCancel={() => close(id)} />;

  return <div className="blind-review">
    <div className="blind-review-bar">
      <p role="status"><strong>{t('blind.progress', { checked, total: cases.length })}</strong></p>
      <progress max={Math.max(1, cases.length)} value={checked} aria-label={t('blind.progress', { checked, total: cases.length })} />
      <div className="blind-review-filters">
        {labels.length > 0 && <Select aria-label={t('blind.filterLabel')} value={label} onChange={event => setLabel(event.target.value)}
          options={[{ value: '', label: t('blind.allLabels', { count: cases.length }) }, ...labels.map(value => ({ value, label: `${value} (${cases.filter(item => item.expected === value).length})` }))]} />}
        <Button type="button" size="sm" aria-pressed={open} onClick={() => setOpen(!open)}>{t('blind.onlyOpen', { count: cases.length - checked })}</Button>
        <Button ref={addButton} type="button" size="sm" disabled={!!drafts[NEW]} onClick={() => setDrafts(all => ({ ...all, [NEW]: { input: '', expected: label || '' } }))}><Plus size={14} aria-hidden="true" />{t('blind.add')}</Button>
      </div>
    </div>
    {cases.length < DECISIVE_CASES && <Notice tone="caution" role="status">{t('blind.tooFew', { count: cases.length, needed: DECISIVE_CASES })}</Notice>}
    {drafts[NEW] && <div className="blind-case" data-editing="">{editor(NEW)}</div>}
    <p className="muted blind-review-keys" id={`keys-${build.build_id}`}>{t('blind.keys')}</p>
    <ol className="blind-case-list" ref={list} aria-label={t('build.casesTitle')} aria-describedby={`keys-${build.build_id}`}>
      {shown.map(item => {
        const number = caseNumber(item), stop = item.id === active ? 0 : -1;
        return <li key={item.id} data-case={item.id} className="blind-case" tabIndex={stop} aria-label={t('blind.caseName', { number, message: item.input, expected: item.expected })}
          data-checked={item.checked ? '' : undefined} data-editing={drafts[item.id] ? '' : undefined} onFocus={() => setCurrent(item.id)} onKeyDown={event => onKey(event, item)}>
          {drafts[item.id] ? editor(item.id, item) : <>
            <span className="blind-case-number" aria-hidden="true">{item.checked ? <Check size={14} /> : number}</span>
            <div className="blind-case-text">
              <p dir="auto">{item.input}</p>
              <p className="blind-case-expected"><span className="muted">{t('build.expected')}:</span> <strong dir="auto" className={sorting ? undefined : 'mono'}>{item.expected}</strong>
                {item.added && <Badge tone="info">{t('blind.addedBy', { name: item.added.by })}</Badge>}
                {item.changed && <Badge tone="info">{t('blind.changedBy', { name: item.changed.by })}</Badge>}</p>
              {item.original && <p className="muted blind-case-original">{t('blind.original')} <span dir="auto">{item.original.input !== item.input && `“${item.original.input}” `}{item.original.expected !== item.expected && item.original.expected}</span></p>}
              {errors[item.id] && <p role="alert" className="blind-case-error">{t('blind.notSaved', { reason: errors[item.id] })}</p>}
            </div>
            <div className="blind-case-actions">
              <Button type="button" size="sm" variant={item.checked ? 'quiet' : 'secondary'} tabIndex={stop} disabled={saving[item.id]} aria-pressed={!!item.checked} aria-label={t(item.checked ? 'blind.keptNamed' : 'blind.keepNamed', { number })} onClick={() => void (item.checked ? uncheck(item) : keep(item))}><Check size={14} aria-hidden="true" />{item.checked ? t('blind.kept') : t('blind.keep')}</Button>
              <Button type="button" size="sm" variant="quiet" tabIndex={stop} disabled={saving[item.id]} aria-label={t('blind.editNamed', { number })} onClick={() => edit(item)}><PenLine size={14} aria-hidden="true" />{t('blind.edit')}</Button>
              <Button type="button" size="sm" variant="quiet" tabIndex={stop} disabled={saving[item.id]} aria-label={t('blind.removeNamed', { number })} onClick={() => void take(item)}><Trash2 size={14} aria-hidden="true" />{t('common.remove')}</Button>
            </div>
          </>}
        </li>;
      })}
    </ol>
    {!shown.length && <p className="muted">{cases.length ? t('blind.noneShown') : t('blind.empty')}</p>}
    {removed.length > 0 && <Disclosure variant="quiet" summary={t('blind.removed', { count: removed.length })}>
      <ul className="blind-removed">{removed.map(item => <li key={item.id}>
        <span dir="auto">{item.input}</span>
        <Button type="button" size="sm" variant="quiet" disabled={saving[item.id]} aria-label={t('blind.putBackNamed', { number: caseNumber(item) })}
          onClick={() => void send(item.id, () => putBackTestCase(token, build.build_id, item.id), t('blind.nowBack', { number: caseNumber(item) }))}><Undo2 size={14} aria-hidden="true" />{t('blind.putBack')}</Button>
        {errors[item.id] && <p role="alert" className="blind-case-error">{t('blind.notSaved', { reason: errors[item.id] })}</p>}
      </li>)}</ul>
    </Disclosure>}
  </div>;
}

function CaseEditor({ draft, labels, json, saving, error, dirty, title, onDraft, onSave, onCancel }: {
  draft: Draft; labels: string[]; json: boolean; saving: boolean; error?: string; dirty: boolean; title: string; onDraft(draft: Draft): void; onSave(): void; onCancel(): void;
}) {
  const complete = !!draft.input.trim() && !!draft.expected.trim();
  function submit(event: FormEvent) { event.preventDefault(); if (complete && !saving) onSave(); }
  return <form className="blind-case-editor" aria-label={title} onSubmit={submit} onKeyDown={event => {
    if (event.key === 'Escape' && !saving) { event.preventDefault(); event.stopPropagation(); onCancel(); }
    else if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) submit(event);
  }}>
    <p className="blind-case-editor-title"><strong>{title}</strong>{dirty && !saving && <Badge tone="caution">{t('blind.unsaved')}</Badge>}</p>
    <MultilineControl label={t('build.input')} value={draft.input} rows={2} maxLength={2000} dir="auto" autoFocus disabled={saving} onChange={event => onDraft({ ...draft, input: event.target.value })} />
    {labels.length ? <Select label={t('blind.answer')} value={draft.expected} disabled={saving} onChange={event => onDraft({ ...draft, expected: event.target.value })}
      options={[...(draft.expected ? [] : [{ value: '', label: t('blind.pickLabel'), disabled: true }]), ...labels.map(value => ({ value, label: value }))]} />
      : <MultilineControl label={t('blind.answer')} hint={json ? t('blind.jsonHint') : undefined} value={draft.expected} rows={2} maxLength={2000} dir="auto" className={json ? 'mono' : undefined} disabled={saving} onChange={event => onDraft({ ...draft, expected: event.target.value })} />}
    {error && <Notice tone="error" role="alert">{t('blind.notSaved', { reason: error })}</Notice>}
    <div data-ui="actions"><Button type="submit" size="sm" variant="primary" disabled={!complete || saving}>{saving ? t('blind.saving') : t('blind.save')}</Button>
      <Button type="button" size="sm" variant="quiet" disabled={saving} onClick={onCancel}>{t('common.cancel')}</Button>
      <span className="muted blind-review-keys">{t('blind.editorKeys')}</span></div>
  </form>;
}
