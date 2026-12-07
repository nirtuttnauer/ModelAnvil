import { GraduationCap } from 'lucide-react';
import { Badge, Checkbox, SegmentedControl, Select } from '../ui';
import { ALPHA_OPTIONS, TEMPERATURE_OPTIONS, distillationBlocker, distillationSummary, teacherModels } from '../../api/distillation';
import type { useDraft } from '../Draft';
import type { TrainingConfiguration } from '../../api/training-workspace';
import type { ModelVersion } from '../../api/training';

type Alpha = typeof ALPHA_OPTIONS[number]['value'];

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
        <h3 id="distillation-title">Learn from a bigger model <Badge tone="info">Experimental</Badge></h3>
        <p>A larger model that shares the same vocabulary shows the small one how likely every next word is, not just the right one. Small models usually pick up more from the same examples this way.</p>
      </div>
    </div>
    <Checkbox label="Use a teacher while training" checked={on} disabled={disabled || !!blocker}
      hint={blocker || 'The teacher only guides training. The saved model is still the small one.'}
      onChange={event => setTeacher(event.target.checked ? String(teachers[0]?.id ?? '') : '')} />
    {on && <>
      <div className="distillation-fields">
        <Select label="Teacher model" value={teacher} disabled={disabled} onChange={event => setTeacher(event.target.value)}
          options={teachers.map(model => ({ value: String(model.id), label: `${model.model_name} · v${model.revision_no}` }))} />
        <Select label="Temperature" hint="Higher shows the student more of the teacher's second choices." value={temperature} disabled={disabled}
          onChange={event => setTemperature(event.target.value)} options={TEMPERATURE_OPTIONS} />
      </div>
      <div className="distillation-listen">
        <span id="distillation-listen-label">What the model listens to</span>
        <SegmentedControl<Alpha> label="What the model listens to" value={(ALPHA_OPTIONS.find(o => o.value === alpha)?.value ?? '0.5') as Alpha}
          onChange={setAlpha} options={ALPHA_OPTIONS.map(option => ({ ...option, disabled }))} />
      </div>
      <div className="distillation-blend">
        <div className="distillation-blend-bar" role="img" aria-label={`${share}% teacher, ${100 - share}% your examples`}>
          <span className="distillation-blend-teacher" style={{ inlineSize: `${share}%` }} />
          <span className="distillation-blend-data" style={{ inlineSize: `${100 - share}%` }} />
        </div>
        <ul className="distillation-legend" aria-hidden="true">
          <li><span className="distillation-dot distillation-blend-teacher" />Teacher <strong>{share}%</strong></li>
          <li><span className="distillation-dot distillation-blend-data" />Your examples <strong>{100 - share}%</strong></li>
        </ul>
      </div>
      <p className="distillation-note">{distillationSummary(temperature, alpha)} Each step also runs the 1.7B teacher, so expect steps to take roughly five times longer. Needs a GPU worker with at least 16 GiB of memory.</p>
    </>}
  </section>;
}
