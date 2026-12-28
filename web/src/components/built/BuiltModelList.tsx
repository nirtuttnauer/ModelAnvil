import { outcomeKey } from '../../api/model-builds';
import { Boxes } from 'lucide-react';
import { StatusBadge, type Tone } from '../ui';
import { modelHash, modelStates, type BuiltModel, type ModelState } from '../../api/built-models';
import { t, tp, type MessageKey } from '../../i18n';

const MODEL_STATE_TONE: Record<ModelState, Tone> = { live: 'success', waiting: 'caution', building: 'running', ready: 'info', stopped: 'error', cancelled: 'neutral' };

export function ModelStates({ model }: { model: BuiltModel }) {
  return <>{modelStates(model).map(state => <StatusBadge key={state} status={state} tone={MODEL_STATE_TONE[state]} label={t(`built.state.${state}`)} />)}</>;
}

/** What a search on the Models page looks through for a model someone built. */
export const builtModelText = (model: BuiltModel) => `${model.name} ${model.app_name} ${model.task ? t(`describe.task.${model.task}` as MessageKey) : ''}`.toLowerCase();

/** One row per model a person built: its name, state, newest result and number of versions. */
export function BuiltModelList({ models }: { models: BuiltModel[] }) {
  return <ul className="models-list">
    {models.map(model => {
      const score = model.current?.evaluation;
      return <li key={model.model_id} className="models-row">
        <span className="models-row-glyph" aria-hidden="true"><Boxes size={18} /></span>
        <div className="models-row-main">
          <h3><a dir="auto" href={modelHash(model.model_id)}>{model.name}</a></h3>
          <p>{[model.task ? t(`describe.task.${model.task}` as MessageKey) : '', score ? `${t('built.score', { passed: score.trained_passed, cases: score.cases })}, ${t(outcomeKey(score))}` : t('built.noScore')].filter(Boolean).join(' · ')}</p>
        </div>
        <div className="models-row-meta">
          <span>{tp('built.count', model.versions_count)}</span>
          {model.live?.version && <span>{t('built.version', { version: model.live.version })}</span>}
          <ModelStates model={model} />
        </div>
      </li>;
    })}
  </ul>;
}
