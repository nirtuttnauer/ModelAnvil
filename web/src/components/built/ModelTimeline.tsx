import { Fragment } from 'react';
import { Disclosure, Section, When } from '../ui';
import { modelHash, type BuiltModelDetail, type TimelineEntry } from '../../api/built-models';
import { timelineText } from '../../api/model-timeline';
import { t, tp } from '../../i18n';

const SHOWN = 6;

type Open = { modelId: string; /** The version that is open on this page. */ shown: number };

/** Opens a version with its test. The one that is open already has no new address to go to, so the reader is taken up to it. */
function VersionLink({ modelId, shown, version }: Open & { version: number }) {
  return <p><a href={modelHash(modelId, version)} onClick={() => { if (version === shown) document.querySelector<HTMLElement>('.model-version-shown')?.focus(); }}>
    {t('timeline.open', { version })}</a></p>;
}

function Entries({ entries, ...open }: Open & { entries: TimelineEntry[] }) {
  return <ol className="model-timeline">{entries.map((entry, index) => {
    const { title, lines, gap } = timelineText(entry);
    return <Fragment key={`${entry.kind}-${entry.at}-${index}`}>
      <li><div><strong>{title}</strong><small className="muted"><When value={entry.at} /></small></div>{lines.map(line => <p key={line}>{line}</p>)}
        {entry.kind === 'made' && <VersionLink {...open} version={entry.version} />}</li>
      {gap && <li className="model-timeline-break">{gap}</li>}
    </Fragment>;
  })}</ol>;
}

/** What each version learned and scored, and every change of the live one. The oldest entry always says when the model was started. */
export function ModelTimeline({ model, shown }: { model: BuiltModelDetail; shown: number }) {
  const entries = model.timeline, open = { modelId: model.model_id, shown };
  const earlier = entries.slice(SHOWN);
  return <Section title={t('timeline.title')} description={t('timeline.intro')}>
    <Entries {...open} entries={earlier.length > 1 ? entries.slice(0, SHOWN) : entries} />
    {earlier.length > 1 && <Disclosure summary={tp('timeline.earlier', earlier.length)} variant="quiet"><Entries {...open} entries={earlier} /></Disclosure>}
  </Section>;
}
