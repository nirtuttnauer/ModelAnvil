import { Fragment } from 'react';
import { Disclosure, Section, When } from '../ui';
import type { TimelineEntry } from '../../api/built-models';
import { timelineText } from '../../api/model-timeline';
import { t, tp } from '../../i18n';

const SHOWN = 6;

function Entries({ entries }: { entries: TimelineEntry[] }) {
  return <ol className="model-timeline">{entries.map((entry, index) => {
    const { title, lines, gap } = timelineText(entry);
    return <Fragment key={`${entry.kind}-${entry.at}-${index}`}>
      <li><div><strong>{title}</strong><small className="muted"><When value={entry.at} /></small></div>{lines.map(line => <p key={line}>{line}</p>)}</li>
      {gap && <li className="model-timeline-break">{gap}</li>}
    </Fragment>;
  })}</ol>;
}

/** What each version learned and scored, and every change of the live one. The oldest entry always says when the model was started. */
export function ModelTimeline({ entries }: { entries: TimelineEntry[] }) {
  const earlier = entries.slice(SHOWN);
  return <Section title={t('timeline.title')} description={t('timeline.intro')}>
    <Entries entries={earlier.length > 1 ? entries.slice(0, SHOWN) : entries} />
    {earlier.length > 1 && <Disclosure summary={tp('timeline.earlier', earlier.length)} variant="quiet"><Entries entries={earlier} /></Disclosure>}
  </Section>;
}
