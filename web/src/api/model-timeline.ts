/** The history of a model in plain sentences. What the record does not say is said to be missing, and never guessed. */
import { madeName } from './made-names.ts';
import { getLocale, t, tp, type MessageKey } from '../i18n/index.ts';
import type { TimelineEntry, Which, Who } from './built-models.ts';

type Live = Extract<TimelineEntry, { kind: 'live' }>;
type Made = Extract<TimelineEntry, { kind: 'made' }>;
export type TimelineText = { title: string; lines: string[]; /** Why the scores on both sides of this entry cannot be compared. */ gap: string | null };

const which = ({ version, name, deleted }: Which) => version ? t('built.version', { version }) : deleted ? t('timeline.deleted') : name ? t('timeline.other', { name }) : t('timeline.otherUnnamed');
const percent = (value: number) => value.toLocaleString(getLocale(), { style: 'percent', maximumFractionDigits: 0 });

export function whoText(who: Who): string {
  if (!who) return t('timeline.who.unknown');
  if (who.kind === 'automatic') return t('timeline.who.automatic');
  if (who.kind === 'key') return t('timeline.who.key', { name: who.name });
  const name = who.name || t('timeline.who.unnamed');
  return who.agent ? t('timeline.who.agent', { name, agent: who.agent }) : name;
}

function whyText({ why }: Live): string {
  if (why.code !== 'compared') return t(`timeline.why.${why.code}` as MessageKey);
  if (!why.against) return t('timeline.why.chosen');
  return t(`timeline.why.compared.${why.outcome === 'better' || why.outcome === 'worse' ? why.outcome : 'unclear'}` as const, { against: why.against });
}

const learnedText = (examples: number | null, corrections: number, added = 0) => [
  [examples ? tp('timeline.examples', examples) : '', added ? tp('timeline.added', added) : '', corrections ? tp('timeline.corrections', corrections) : ''].filter(Boolean).join(' ')].filter(Boolean);

function scoreText({ score, test, compared }: Made): string {
  if (!score) return t('timeline.score.none');
  const own = test ? t('timeline.score.test', { ...test, name: madeName(test.name), ...score }) : t('timeline.score', score);
  return compared ? `${own} ${t('timeline.score.same', compared)}` : own;
}

export function timelineText(entry: TimelineEntry): TimelineText {
  if (entry.kind === 'created') return { title: t('timeline.created'), lines: entry.who ? [t('timeline.by', { who: whoText(entry.who) })] : [], gap: null };
  if (entry.kind === 'made') return {
    title: t('timeline.made', { version: which({ version: entry.version, name: null }) }),
    lines: [...learnedText(entry.examples, entry.corrections, entry.examples_added), scoreText(entry)],
    gap: entry.test_changed && t(`timeline.break.${entry.test_changed}` as const),
  };
  const { how, learned } = entry, who = whoText(entry.who), scores = learned?.scores;
  return {
    title: t(`timeline.live.${how === 'canary' ? 'deploy' : how}` as const, { version: which(entry) }),
    lines: [how === 'start' ? t('timeline.by.start', { who }) : entry.from ? t('timeline.by.from', { who, old: which(entry.from) }) : t('timeline.by.first', { who }), whyText(entry),
      ...(learned ? learnedText(learned.examples, learned.corrections) : []),
      ...(scores ? [t('timeline.score.protected', { after: percent(scores.after), base: percent(scores.base) })] : [])],
    gap: null,
  };
}
