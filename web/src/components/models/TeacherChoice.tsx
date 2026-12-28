import { useId } from 'react';
import { Radio, Select } from '../ui';
import { THIS_COMPUTER, type TeacherOption } from '../../api/model-spec';
import type { TeacherChoice as LocalModel } from '../../api/model-builds';
import { t } from '../../i18n';
import './teacher-choice.css';

/** Who writes a build's examples: a model here, or one outside with exactly what it receives. Nothing outside is ever preselected. */
export function TeacherChoice({ value, local, outside, disabled, onChange }: {
  value: string;
  /** Chat models on this computer, or null while that is not known. */
  local: LocalModel[] | null;
  outside: TeacherOption[]; disabled?: boolean; onChange(value: string): void;
}) {
  const id = useId();
  const far = outside.find(item => item.id === value);
  const near = !!value && !far;
  const empty = local?.length === 0;
  return <fieldset className="teacher-choice" disabled={disabled} aria-describedby={`${id}-intro`}>
    <legend>{t('build.choice.title')}</legend>
    <p id={`${id}-intro`} className="muted">{t('build.choice.intro')}</p>
    <div className="teacher-option" data-chosen={near || undefined}>
      <Radio name={id} checked={near} onChange={() => onChange(THIS_COMPUTER)} label={t('build.choice.local')} hint={t(empty ? 'build.choice.localNone' : 'build.choice.localHint')} />
      {near && local && local.length > 1 && <Select label={t('build.choice.which')} value={value} onChange={event => onChange(event.target.value)}
        options={[{ value: THIS_COMPUTER, label: t('build.choice.largest') }, ...local.map(model => ({ value: model.id, label: model.name }))]} />}
    </div>
    {outside.length === 0 ? <p className="muted">{t('build.choice.outsideNone')}</p> : <div className="teacher-option" data-chosen={!!far || undefined}>
      <Radio name={id} checked={!!far} onChange={() => onChange(outside[0].id)} label={outside.length === 1 ? `${t('build.choice.outside')}: ${outside[0].name}` : t('build.choice.outside')} hint={t('build.choice.outsideHint')} />
      {far && <>
        {outside.length > 1 && <Select label={t('build.choice.which')} value={value} onChange={event => onChange(event.target.value)}
          options={outside.map(model => ({ value: model.id, label: model.name }))} />}
        <div className="teacher-receives" role="status">
          <strong>{t('build.choice.receives', { provider: far.provider ?? '' })}</strong>
          <ul>{far.receives.map(kind => <li key={kind}>{t(`build.choice.kind.${kind}`)}</li>)}</ul>
          <p>{t('build.choice.notSent')}{far.host && far.host !== far.provider ? ` ${t('build.choice.address', { host: far.host })}` : ''}</p>
          <p>{t(far.prompt_use === 'may_learn' ? 'build.choice.may_learn' : 'build.choice.unknown', { provider: far.provider ?? '' })}</p>
          <p>{t('build.choice.cost')}</p>
        </div>
      </>}
    </div>}
  </fieldset>;
}
