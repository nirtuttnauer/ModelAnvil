import { useEffect, useState } from 'react';
import { Puzzle, SlidersHorizontal } from 'lucide-react';
import { pluginContributions, presetDraft, RECIPE_LABELS, type Contributions } from '../../api/plugins';
import type { useDraft } from '../shared/Draft';
import type { TrainingConfiguration } from '../../api/training-workspace';
import { t } from '../../i18n';

type Preset = Contributions['training_presets'][number];

function rate(value?: number) {
  return value === undefined ? t('train.preset.default') : value.toExponential(0);
}

/** Training presets from enabled plugins: one click sets the method, steps, learning rate and validation interval. */
export function TrainingPresetPicker({ token, draft, refreshKey }: {
  token: string; draft: ReturnType<typeof useDraft<TrainingConfiguration>>; refreshKey: number;
}) {
  const [presets, setPresets] = useState<Preset[] | null>(null);
  const [applied, setApplied] = useState<{ key: string; message: string } | null>(null);
  const [mode] = draft.field('mode');
  const setters = {
    recipe: draft.field('recipe')[1], preset: draft.field('preset')[1], steps: draft.field('steps')[1],
    learningRate: draft.field('learningRate')[1], validationInterval: draft.field('validationInterval')[1], seed: draft.field('seed')[1],
  } as Record<string, (value: string) => void>;

  useEffect(() => {
    let live = true;
    pluginContributions(token).then(value => { if (live) setPresets(value.training_presets ?? []); }).catch(() => { if (live) setPresets([]); });
    return () => { live = false; };
  }, [token, refreshKey]);

  if (presets === null) return null;
  if (!presets.length) {
    return <p className="training-full training-presets-empty"><Puzzle size={14} aria-hidden="true" />
      {t('train.preset.install')} <a href="#plugins">{t('nav.plugins')}</a></p>;
  }

  function apply(preset: Preset) {
    const { fields, unsupported } = presetDraft(preset, mode);
    for (const [name, value] of Object.entries(fields)) setters[name]?.(value);
    const recipe = RECIPE_LABELS[preset.recipe] ?? preset.recipe;
    setApplied({
      key: `${preset.plugin}/${preset.id}`,
      message: unsupported
        ? t('train.preset.appliedUnsupported', { name: preset.name, steps: preset.steps, recipe })
        : t('train.preset.applied', { name: preset.name, steps: preset.steps, recipe }),
    });
  }

  return <section className="training-full training-presets" aria-labelledby="training-presets-title">
    <header>
      <h2 id="training-presets-title"><SlidersHorizontal size={16} aria-hidden="true" />{t('train.preset.title')}</h2>
      <p>{t('train.preset.intro')}</p>
    </header>
    <div className="training-preset-grid" role="group" aria-label={t('train.preset.title')}>
      {presets.map(preset => {
        const key = `${preset.plugin}/${preset.id}`;
        return <button key={key} type="button" className="training-preset" aria-pressed={applied?.key === key} onClick={() => apply(preset)}
          title={preset.notes || preset.description}>
          <span className="training-preset-top"><strong>{preset.name}</strong>{preset.model_size && <span className="training-preset-size">{preset.model_size}</span>}</span>
          <span className="training-preset-description">{preset.description}</span>
          <span className="training-preset-facts">
            <span>{RECIPE_LABELS[preset.recipe] ?? preset.recipe}</span><span>{t('train.preset.steps', { count: preset.steps })}</span><span>LR {rate(preset.learning_rate)}</span>
          </span>
          <span className="training-preset-source">{preset.plugin_name}</span>
        </button>;
      })}
    </div>
    {applied && <p className="training-preset-applied" role="status">{applied.message}</p>}
  </section>;
}
