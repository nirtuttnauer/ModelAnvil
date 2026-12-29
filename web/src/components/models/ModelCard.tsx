import { useEffect, useState } from 'react';
import { CheckCircle2, Download, ExternalLink, GraduationCap, ShieldCheck } from 'lucide-react';
import { Badge, Button, Dialog, KeyValueList, LinkButton, Notice, Stat, StatRow } from '../ui';
import { Feedback } from '../shared/Feedback';
import { MarkdownResponse } from '../shared/MarkdownResponse';
import { apiRequest, errorMessage } from '../../api/client';
import { formatMemory } from '../../api/model-hardware';
import {
  FIT_LABEL, FIT_TONE, benchmarkScale, compactTokens, compactCount, compactParameters, downloadOptions, licenseLabel,
  presetForOption, relativeDate, type Capacity, type ModelCardData, type ModelPreset, type StaffPick,
  pickText, TAG_TRAINS,
} from '../../api/model-hub';
import { t } from '../../i18n';

/** Everything to decide on one Hub model: files with fit and size, benchmarks, and the model card text. */
export function ModelCard({ token, repo, pick, capacity, onClose, onDownload }: {
  token: string; repo: string | null; pick?: StaffPick; capacity: Capacity | null; onClose(): void; onDownload(preset: ModelPreset): void;
}) {
  const [card, setCard] = useState<ModelCardData | null>(null);
  const [error, setError] = useState('');
  const [choice, setChoice] = useState('');
  useEffect(() => {
    if (!repo || !token.trim()) return;
    const controller = new AbortController();
    setCard(null); setError(''); setChoice('');
    apiRequest<ModelCardData>(`/api/v1/model-imports/card/?repo_id=${encodeURIComponent(repo)}`, token, { signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) setCard(value); })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [repo, token]);

  const options = card ? downloadOptions(card, capacity) : [];
  const selected = options.find(item => item.id === choice) || options.find(item => item.recommended && !item.blocked) || options.find(item => !item.blocked);
  const title = pick?.name || repo?.split('/')[1] || t('train.summary.model');
  const scored = card?.benchmarks.filter(item => benchmarkScale(item.value) !== null) || [];
  const raw = card?.benchmarks.filter(item => benchmarkScale(item.value) === null) || [];

  return <Dialog open={!!repo} onClose={onClose} size="lg" title={title} description={repo || undefined} className="model-card-dialog"
    footer={card && <div data-ui="actions" className="model-card-footer">
      <LinkButton variant="quiet" href={`https://huggingface.co/${card.repo_id}`} target="_blank" rel="noreferrer"><ExternalLink size={15} aria-hidden="true" />Hugging Face</LinkButton>
      <Button type="button" variant="primary" disabled={!selected} onClick={() => selected && onDownload(presetForOption(card, selected, pick?.name))}>
        <Download size={15} aria-hidden="true" />{selected ? `${t('models.download', { name: selected.label })}${selected.byteSize ? ` · ${formatMemory(selected.byteSize)}` : ''}` : t('models.nothingToDownload')}
      </Button>
    </div>}>
    {error && <Feedback state="error" title={t('models.card.unavailable')} description={error} />}
    {!card && !error && <Feedback state="loading" title={t('models.card.loading')} />}
    {card && <div className="model-card">
      {pick && <p className="model-card-lede">{pickText(pick.summary)}</p>}
      <div className="model-card-badges">
        <Badge>{licenseLabel(card.license)}</Badge>
        {card.private && <Badge tone="info">{t('hubdata.private')}</Badge>}
        {card.gated && <Badge tone="caution">{t('hubdata.gated')}</Badge>}
        {card.task && <Badge tone="info">{card.task.replace(/-/g, ' ')}</Badge>}
        {(card.training_supported || pick?.tags.includes(TAG_TRAINS)) && <Badge tone="success">{t('models.fineTuneReady')}</Badge>}
        {card.tags.filter(tag => !['gguf', 'safetensors', 'transformers', 'mlx', 'text-generation', 'endpoints_compatible', 'region:us'].includes(tag)).slice(0, 5).map(tag => <Badge key={tag}>{tag}</Badge>)}
      </div>
      <StatRow>
        <Stat label={t('models.parameters')} value={compactParameters(card.parameters) || '–'} />
        <Stat label={t('models.context')} value={compactTokens(card.context_length) || '–'} />
        <Stat label={t('models.downloads')} value={compactCount(card.downloads)} hint={t('models.last30')} />
        <Stat label={t('models.likes')} value={compactCount(card.likes)} />
        <Stat label={t('run.updated')} value={relativeDate(card.last_modified) || '–'} />
      </StatRow>

      {card.gated && <Notice tone="caution"><ShieldCheck size={16} aria-hidden="true" /> {t('models.card.gated')} <a href={`https://huggingface.co/${card.repo_id}`} target="_blank" rel="noreferrer">{t('models.card.acceptTerms')}</a> {t('models.card.acceptAfter')}</Notice>}
      {card.training_supported && <Notice tone="success"><GraduationCap size={16} aria-hidden="true" /> {t('models.card.trainable')} <a href="#training">{t('models.trainIt')}</a></Notice>}

      <section className="model-card-section" aria-labelledby="model-card-files">
        <div className="model-card-section-head"><h3 id="model-card-files">{t('models.card.chooseVersion')}</h3>
          <span className="muted">{capacity ? t('models.card.comparedWith', { name: capacity.name, memory: formatMemory(capacity.bytes) }) : t('models.card.connect')}</span></div>
        {!options.length && <p className="muted">{t('models.card.noFiles')}</p>}
        <div className="model-card-options" role="radiogroup" aria-label={t('models.card.versionToDownload')}>
          {options.map(option => {
            const active = option.id === selected?.id;
            return <label key={option.id} className="model-card-option" data-selected={active || undefined} data-blocked={option.blocked ? true : undefined}>
              <input type="radio" name="model-card-version" value={option.id} checked={active} disabled={!!option.blocked} onChange={() => setChoice(option.id)} />
              <span className="model-card-option-main">
                <span className="model-card-option-name"><code>{option.label}</code>{option.recommended && <span className="model-card-recommended"><CheckCircle2 size={13} aria-hidden="true" />{t('train.plan.recommended')}</span>}</span>
                <small>{option.blocked || option.detail}</small>
              </span>
              <span className="model-card-option-size">{option.byteSize ? formatMemory(option.byteSize) : t('models.card.sizeUnknown')}<small>{option.required ? t('models.card.toRun', { memory: formatMemory(option.required) }) : ''}</small></span>
              <Badge tone={FIT_TONE[option.fit]}>{FIT_LABEL[option.fit]}</Badge>
            </label>;
          })}
        </div>
        {selected && <div data-ui="actions"><Button type="button" variant="primary" onClick={() => onDownload(presetForOption(card, selected, pick?.name))}>
          <Download size={15} aria-hidden="true" />{t('models.download', { name: selected.label })}{selected.byteSize ? ` · ${formatMemory(selected.byteSize)}` : ''}</Button></div>}
      </section>

      <section className="model-card-section" aria-labelledby="model-card-bench">
        <div className="model-card-section-head"><h3 id="model-card-bench">{t('models.card.benchmarks')}</h3><span className="muted">{t('models.card.benchmarksSource')}</span></div>
        {!card.benchmarks.length && <p className="muted">{t('models.card.noBenchmarks')}</p>}
        {scored.length > 0 && <ul className="model-card-bench">{scored.map((item, index) => {
          const scale = benchmarkScale(item.value) as number;
          return <li key={`${item.dataset}-${item.metric}-${index}`}>
            <span className="model-card-bench-name">{item.dataset || item.task || t('models.card.benchmark')}<small>{item.metric}{item.verified && <> · <ShieldCheck size={12} aria-hidden="true" /> {t('models.card.verified')}</>}</small></span>
            <span className="model-card-bench-bar" aria-hidden="true"><span style={{ width: `${Math.min(100, scale)}%` }} /></span>
            <strong>{Number(scale.toFixed(1))}</strong>
          </li>;
        })}</ul>}
        {raw.length > 0 && <KeyValueList columns={2} items={raw.map((item, index) => ({ key: String(index), label: `${item.dataset || item.task} · ${item.metric}`, value: item.value.toLocaleString() }))} />}
      </section>

      {(card.languages.length > 0 || card.datasets.length > 0 || card.base_model) && <KeyValueList columns={2} items={[
        ...(card.base_model ? [{ label: t('models.card.basedOn'), value: card.base_model }] : []),
        ...(card.languages.length ? [{ label: t('models.card.languages'), value: card.languages.join(', ') }] : []),
        ...(card.datasets.length ? [{ label: t('models.card.trainingData'), value: card.datasets.join(', ') }] : []),
      ]} />}

      <section className="model-card-section" aria-labelledby="model-card-readme">
        <div className="model-card-section-head"><h3 id="model-card-readme">{t('models.card.title')}</h3>{card.readme_truncated && <span className="muted">{t('models.card.shortened')}</span>}</div>
        {card.readme ? <div className="model-card-readme" tabIndex={0} role="region" aria-label={t('models.card.text')} dir="auto"><MarkdownResponse text={card.readme} /></div> : <p className="muted">{t('models.card.noReadme')}</p>}
      </section>
    </div>}
  </Dialog>;
}
