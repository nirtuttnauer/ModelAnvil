import { useEffect, useState } from 'react';
import { CheckCircle2, Download, ExternalLink, GraduationCap, ShieldCheck } from 'lucide-react';
import { Badge, Button, Dialog, KeyValueList, LinkButton, Notice, Stat, StatRow } from '../ui';
import { Feedback } from '../Feedback';
import { MarkdownResponse } from '../MarkdownResponse';
import { apiRequest, errorMessage } from '../../api/client';
import { formatMemory } from '../../api/model-hardware';
import {
  FIT_LABEL, FIT_TONE, benchmarkScale, compactContext, compactCount, compactParameters, downloadOptions, licenseLabel,
  presetForOption, relativeDate, type Capacity, type ModelCardData, type ModelPreset, type StaffPick,
} from '../../api/model-hub';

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
  const title = pick?.name || repo?.split('/')[1] || 'Model';
  const scored = card?.benchmarks.filter(item => benchmarkScale(item.value) !== null) || [];
  const raw = card?.benchmarks.filter(item => benchmarkScale(item.value) === null) || [];

  return <Dialog open={!!repo} onClose={onClose} size="lg" title={title} description={repo || undefined} className="model-card-dialog"
    footer={card && <div data-ui="actions" className="model-card-footer">
      <LinkButton variant="quiet" href={`https://huggingface.co/${card.repo_id}`} target="_blank" rel="noreferrer"><ExternalLink size={15} aria-hidden="true" />Hugging Face</LinkButton>
      <Button type="button" variant="primary" disabled={!selected} onClick={() => selected && onDownload(presetForOption(card, selected, pick?.name))}>
        <Download size={15} aria-hidden="true" />{selected ? `Download ${selected.label}${selected.byteSize ? ` · ${formatMemory(selected.byteSize)}` : ''}` : 'Nothing to download'}
      </Button>
    </div>}>
    {error && <Feedback state="error" title="Model details are unavailable" description={error} />}
    {!card && !error && <Feedback state="loading" title="Loading model details…" />}
    {card && <div className="model-card">
      {pick && <p className="model-card-lede">{pick.summary}</p>}
      <div className="model-card-badges">
        <Badge>{licenseLabel(card.license)}</Badge>
        {card.private && <Badge tone="info">Private</Badge>}
        {card.gated && <Badge tone="caution">Access required</Badge>}
        {card.task && <Badge tone="info">{card.task.replace(/-/g, ' ')}</Badge>}
        {(card.training_supported || pick?.tags.includes('Fine-tune ready')) && <Badge tone="success">Fine-tune ready</Badge>}
        {card.tags.filter(tag => !['gguf', 'safetensors', 'transformers', 'mlx', 'text-generation', 'endpoints_compatible', 'region:us'].includes(tag)).slice(0, 5).map(tag => <Badge key={tag}>{tag}</Badge>)}
      </div>
      <StatRow>
        <Stat label="Parameters" value={compactParameters(card.parameters) || '–'} />
        <Stat label="Context" value={compactContext(card.context_length).replace(' context', '') || '–'} />
        <Stat label="Downloads" value={compactCount(card.downloads)} hint="last 30 days" />
        <Stat label="Likes" value={compactCount(card.likes)} />
        <Stat label="Updated" value={relativeDate(card.last_modified) || '–'} />
      </StatRow>

      {card.gated && <Notice tone="caution"><ShieldCheck size={16} aria-hidden="true" /> The author asks you to accept their terms first. <a href={`https://huggingface.co/${card.repo_id}`} target="_blank" rel="noreferrer">Accept them on Hugging Face</a> with the account connected to this project, then download.</Notice>}
      {card.training_supported && <Notice tone="success"><GraduationCap size={16} aria-hidden="true" /> ModelAnvil's guided recipe can fine-tune this model. Download it, then start from <a href="#training">Fine-tune</a>.</Notice>}

      <section className="model-card-section" aria-labelledby="model-card-files">
        <div className="model-card-section-head"><h3 id="model-card-files">Choose a version</h3>
          <span className="muted">{capacity ? `Compared with ${capacity.name}, ${formatMemory(capacity.bytes)}` : 'Connect a computer to check fit'}</span></div>
        {!options.length && <p className="muted">This repository has no files ModelAnvil can import (single-file GGUF or Safetensors weights).</p>}
        <div className="model-card-options" role="radiogroup" aria-label="Version to download">
          {options.map(option => {
            const active = option.id === selected?.id;
            return <label key={option.id} className="model-card-option" data-selected={active || undefined} data-blocked={option.blocked ? true : undefined}>
              <input type="radio" name="model-card-version" value={option.id} checked={active} disabled={!!option.blocked} onChange={() => setChoice(option.id)} />
              <span className="model-card-option-main">
                <span className="model-card-option-name"><code>{option.label}</code>{option.recommended && <span className="model-card-recommended"><CheckCircle2 size={13} aria-hidden="true" />Recommended</span>}</span>
                <small>{option.blocked || option.detail}</small>
              </span>
              <span className="model-card-option-size">{option.byteSize ? formatMemory(option.byteSize) : 'Size unknown'}<small>{option.required ? `~${formatMemory(option.required)} to run` : ''}</small></span>
              <Badge tone={FIT_TONE[option.fit]}>{FIT_LABEL[option.fit]}</Badge>
            </label>;
          })}
        </div>
        {selected && <div data-ui="actions"><Button type="button" variant="primary" onClick={() => onDownload(presetForOption(card, selected, pick?.name))}>
          <Download size={15} aria-hidden="true" />Download {selected.label}{selected.byteSize ? ` · ${formatMemory(selected.byteSize)}` : ''}</Button></div>}
      </section>

      <section className="model-card-section" aria-labelledby="model-card-bench">
        <div className="model-card-section-head"><h3 id="model-card-bench">Benchmarks</h3><span className="muted">From the model card’s structured results</span></div>
        {!card.benchmarks.length && <p className="muted">No structured results are published for this repository. Reported scores, if any, are in the model card below.</p>}
        {scored.length > 0 && <ul className="model-card-bench">{scored.map((item, index) => {
          const scale = benchmarkScale(item.value) as number;
          return <li key={`${item.dataset}-${item.metric}-${index}`}>
            <span className="model-card-bench-name">{item.dataset || item.task || 'Benchmark'}<small>{item.metric}{item.verified && <> · <ShieldCheck size={12} aria-hidden="true" /> verified</>}</small></span>
            <span className="model-card-bench-bar" aria-hidden="true"><span style={{ width: `${Math.min(100, scale)}%` }} /></span>
            <strong>{Number(scale.toFixed(1))}</strong>
          </li>;
        })}</ul>}
        {raw.length > 0 && <KeyValueList columns={2} items={raw.map((item, index) => ({ key: String(index), label: `${item.dataset || item.task} · ${item.metric}`, value: item.value.toLocaleString() }))} />}
      </section>

      {(card.languages.length > 0 || card.datasets.length > 0 || card.base_model) && <KeyValueList columns={2} items={[
        ...(card.base_model ? [{ label: 'Based on', value: card.base_model }] : []),
        ...(card.languages.length ? [{ label: 'Languages', value: card.languages.join(', ') }] : []),
        ...(card.datasets.length ? [{ label: 'Training data', value: card.datasets.join(', ') }] : []),
      ]} />}

      <section className="model-card-section" aria-labelledby="model-card-readme">
        <div className="model-card-section-head"><h3 id="model-card-readme">Model card</h3>{card.readme_truncated && <span className="muted">Shortened. The full card is on Hugging Face.</span>}</div>
        {card.readme ? <div className="model-card-readme" tabIndex={0} role="region" aria-label="Model card text"><MarkdownResponse text={card.readme} /></div> : <p className="muted">This repository has no model card.</p>}
      </section>
    </div>}
  </Dialog>;
}
