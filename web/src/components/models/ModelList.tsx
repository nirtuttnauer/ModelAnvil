import { AudioLines, Box, Image, MessageSquareText, Search, ShieldCheck, type LucideIcon } from 'lucide-react';
import { Badge, Button, StatusBadge } from '../ui';
import { taskLabel, versionsOf, type Model, type ModelVersion } from '../../api/models';
import { t, tp } from '../../i18n';

const glyphs: [RegExp, LucideIcon][] = [
  [/retriev|rank|embed|search/, Search],
  [/verif|judge|reward|classif/, ShieldCheck],
  [/image|vision/, Image],
  [/audio|speech|asr|tts/, AudioLines],
  [/text|chat|generat|reason|support|instruct/, MessageSquareText],
];

/** A task-based glyph so a list of models scans by kind at a glance. */
function modelGlyph(tasks: string[]): LucideIcon {
  const text = tasks.join(' ').toLowerCase();
  return glyphs.find(([pattern]) => pattern.test(text))?.[1] || Box;
}

/** One row per model: name, one line, task badges and the latest version state. */
export function ModelList({ models, versions, selected, onSelect }: { models: Model[]; versions: ModelVersion[]; selected: string | null; onSelect(id: string): void }) {
  if (!models.length) return null;
  return <ul className="models-list">
    {models.map(model => {
      const own = versionsOf(model, versions); const latest = own[0]; const active = model.model_id === selected;
      const Glyph = modelGlyph(model.intended_tasks);
      return <li key={model.model_id} className={active ? 'models-row models-row-selected' : 'models-row'}>
        <span className="models-row-glyph" aria-hidden="true"><Glyph size={18} /></span>
        <div className="models-row-main">
          <h3>{model.name}</h3>
          <p>{model.description || t('models.noDescription')}</p>
          {model.intended_tasks.length > 0 && <div data-ui="actions">{model.intended_tasks.map(task => <Badge key={task}>{taskLabel(task)}</Badge>)}</div>}
        </div>
        <div className="models-row-meta">
          {latest ? <><span>{tp('models.versions', own.length)} · {t('models.latest', { revision: latest.revision_no })}</span><StatusBadge status={latest.state} /></> : <span>{t('models.noVersions')}</span>}
          <Button type="button" size="sm" variant={active ? 'primary' : 'secondary'} aria-label={t('models.inspectName', { name: model.name })} aria-pressed={active} onClick={() => onSelect(model.model_id)}>{t('data.inspect')}</Button>
        </div>
      </li>;
    })}
  </ul>;
}
