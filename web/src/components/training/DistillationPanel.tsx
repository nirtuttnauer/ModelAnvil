import { shownRevision } from '../../api/model-names';
import { GraduationCap } from 'lucide-react';
import { Badge, Checkbox, SegmentedControl, Select } from '../ui';
import { ALPHA_VALUES, alphaOptions, temperatureOptions, distillationBlocker, distillationSummary, teacherModels, type Alpha } from '../../api/distillation';
import type { useDraft } from '../shared/Draft';
import type { TrainingConfiguration } from '../../api/training-workspace';
import type { ModelVersion } from '../../api/training';
import { t } from '../../i18n';



/** Optional teacher for a small model: soft targets from a bigger model with the same tokenizer. */
export function DistillationPanel({ draft, models, disabled }: { draft: ReturnType<typeof useDraft<TrainingConfiguration>>; models: ModelVersion[]; disabled?: boolean }) {
  const [base] = draft.field('base'), [recipe] = draft.field('recipe');
  const [teacher, setTeacher] = draft.field('teacher');
  const [temperature, setTemperature] = draft.field('distillTemperature'), [alpha, setAlpha] = draft.field('distillAlpha');
  const teachers = teacherModels(models);
  const student = models.find(model => String(model.id) === base);
  const blocker = distillationBlocker(student, teachers, recipe);
  const on = !blocker && !!teacher;
  const share = Math.round(Number(alpha) * 100);
  return <section className="training-full distillation-panel" aria-labelledby="distillation-title">
    <div className="distillation-head">
      <span className="distillation-icon" aria-hidden="true"><GraduationCap size={18} /></span>
      <div>
        <h3 id="distillation-title">{t('train.distill.title')} <Badge tone="info">{t('train.experimental')}</Badge></h3>
        <p>{t('train.distill.body')}</p>
      </div>
    </div>
    <Checkbox label={t('train.distill.use')} checked={on} disabled={disabled || !!blocker}
      hint={blocker || t('train.distill.useHint')}
      onChange={event => setTeacher(event.target.checked ? String(teachers[0]?.id ?? '') : '')} />
    {on && <>
      <div className="distillation-fields">
        <Select label={t('train.distill.teacher')} value={teacher} disabled={disabled} onChange={event => setTeacher(event.target.value)}
          options={teachers.map(model => ({ value: String(model.id), label: shownRevision(model, ' · v') }))} />
        <Select label={t('train.distill.temperature')} hint={t('train.distill.temperatureHint')} value={temperature} disabled={disabled}
          onChange={event => setTemperature(event.target.value)} options={temperatureOptions()} />
      </div>
      <div className="distillation-listen">
        <span id="distillation-listen-label">{t('train.distill.listen')}</span>
        <SegmentedControl<Alpha> label={t('train.distill.listen')} value={(ALPHA_VALUES.find(value => value === alpha) ?? '0.5') as Alpha}
          onChange={setAlpha} options={alphaOptions().map(option => ({ ...option, disabled }))} />
      </div>
      <div className="distillation-blend">
        <div className="distillation-blend-bar" role="img" aria-label={t('train.distill.blend', { teacher: share, examples: 100 - share })}>
          <span className="distillation-blend-teacher" style={{ inlineSize: `${share}%` }} />
          <span className="distillation-blend-data" style={{ inlineSize: `${100 - share}%` }} />
        </div>
        <ul className="distillation-legend" aria-hidden="true">
          <li><span className="distillation-dot distillation-blend-teacher" />{t('train.distill.teacherShare')} <strong>{share}%</strong></li>
          <li><span className="distillation-dot distillation-blend-data" />{t('train.distill.examplesShare')} <strong>{100 - share}%</strong></li>
        </ul>
      </div>
      <p className="distillation-note">{distillationSummary(temperature, alpha)} {t('train.distill.cost')}</p>
    </>}
  </section>;
}
