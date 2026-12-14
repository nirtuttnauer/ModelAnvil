import { Checkbox, MultilineField } from '../ui';
import { useId } from 'react';
import { dataLabel, TextContent } from '../shared/DataInspector';
import { ObjectFields } from '../shared/FormEditors';
import { readFieldState, writeFieldState, type FieldState } from '../shared/form-data';
import '../shared/workbench-components.css';
import { t } from '../../i18n';

export interface ContextBlock {
  key: string; label?: string; content: string; role?: string; essential?: boolean;
  status?: 'Included' | 'Omitted' | 'Saved template'; tokenCount?: number;
  override?: boolean;
}
export function ContextBlockEditor({ blocks, onChange, onOverride, disabled, title = t('ctxb.title') }: {
  blocks: ContextBlock[]; onChange?: (key: string, content: string) => void; disabled?: boolean; title?: string;
  onOverride?: (key: string, enabled: boolean) => void;
}) {
  const id = useId();
  return <fieldset className="context-block-editor" disabled={disabled}><legend>{title}</legend>
    {!blocks.length && <p className="wb-empty">{t('ctxb.none')}</p>}
    <div className="context-editor-grid">{blocks.map((block, index) => <section className={`context-editor-card ${block.status === 'Omitted' ? 'context-omitted' : ''}`} key={block.key} aria-label={t('ctxb.block', { name: block.label || dataLabel(block.key) })}>
      <div className="wb-row"><strong>{block.label || dataLabel(block.key)}</strong>{block.status && <span className="wb-status">{t(`ctxb.status.${block.status}`)}</span>}</div>
      <p className="wb-muted">{block.role && t('ctxb.role', { role: block.role })}{block.essential == null ? t('ctxb.priorityUnknown') : block.essential ? t('ctxb.essential') : t('ctxb.optional')}</p>
      {onOverride && <Checkbox label={t('ctxb.override', { name: block.label || dataLabel(block.key) })} checked={!!block.override} onChange={e => onOverride(block.key, e.target.checked)} />}
      {onChange ? <><label htmlFor={`${id}-${index}`}>{block.label || dataLabel(block.key)}{onOverride ? t('ctxb.overrideSuffix') : ''}</label><MultilineField id={`${id}-${index}`} aria-label={`${block.label || dataLabel(block.key)}${onOverride ? t('ctxb.overrideSuffix') : ''}`} rows={4} disabled={onOverride && !block.override} required={!onOverride && block.essential} value={block.content} onChange={e => onChange(block.key, e.target.value)} /></> : <TextContent text={block.content} />}
      {block.tokenCount != null && <p className="wb-muted wb-number">{t('ctxb.tokens', { count: block.tokenCount.toLocaleString() })}</p>}
      {block.status === 'Omitted' && <p className="wb-warning">{t('ctxb.omittedNote')}</p>}
    </section>)}</div>
  </fieldset>;
}

export function ContextBlockInputs({ blocks, value, onChange, disabled }: { blocks: ContextBlock[]; value: string; onChange(value: string): void; disabled?: boolean }) {
  let state: FieldState;
  try { state = readFieldState(value); } catch { return <ObjectFields title={t('ctxb.runtimeInputs')} value={value} disabled={disabled} onChange={onChange} />; }
  const unsupported = state.fields.some(field => blocks.some(block => block.key === field.name) && field.kind !== 'text');
  function setOverride(key: string, text?: string) {
    const fields = state.fields.filter(field => field.name !== key);
    if (text !== undefined) fields.push({ id: crypto.randomUUID(), name: key, kind: 'text', text, children: [] });
    onChange(writeFieldState({ ...state, fields }));
  }
  return <div>
    {unsupported ? <p className="wb-warning">{t('ctxb.structured')}</p> : <ContextBlockEditor title={t('ctxb.runtimeOverrides')} disabled={disabled}
      blocks={blocks.map(block => { const field = state.fields.find(field => field.name === block.key); return { ...block, override: !!field, content: field?.text ?? block.content }; })}
      onOverride={(key, enabled) => setOverride(key, enabled ? blocks.find(block => block.key === key)?.content || '' : undefined)}
      onChange={(key, text) => setOverride(key, text)} />}
    <details open={unsupported || undefined}><summary>{t('ctxb.additional')}</summary><ObjectFields title={t('ctxb.runtimeInputs')} description={t('ctxb.additionalDesc')} value={value} disabled={disabled} nameLabel={t('ctxb.blockKey')} valueLabel={t('ctxb.blockContent')} suggestions={blocks.map(block => block.key)} onChange={onChange} /></details>
  </div>;
}
