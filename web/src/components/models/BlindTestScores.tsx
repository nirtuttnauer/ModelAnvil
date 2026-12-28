import { CircleHelp, Equal, TrendingDown, TrendingUp, type LucideIcon } from 'lucide-react';
import { percent, type BuildVerdict, type ScoreRange, type TestAuthor } from '../../api/model-builds';
import { t, type MessageKey } from '../../i18n';
import './blind-test.css';

export type BlindTestSide = { passed: number; score: number | null; range: ScoreRange | null };
const ICON: Record<BuildVerdict, LucideIcon> = { better: TrendingUp, worse: TrendingDown, no_clear_difference: Equal, too_few_cases: CircleHelp };

/** The outcome in words, with what it means and, on a build, what to do next. Colour only repeats the words. */
export function BlindTestOutcome({ outcome, next }: { outcome: BuildVerdict; next?: boolean }) {
  return <Outcome outcome={outcome} title={t(`build.verdict.${outcome}` as MessageKey)} body={t(`build.verdict.${outcome}.body` as MessageKey)} next={next ? t(`build.verdict.${outcome}.next` as MessageKey) : ''} />;
}

export function Outcome({ outcome, title, body, next }: { outcome: BuildVerdict; title: string; body: string; next?: string }) {
  const Icon = ICON[outcome];
  return <div className="blind-outcome" data-outcome={outcome}>
    <Icon size={20} aria-hidden="true" />
    <div><strong>{title}</strong><p>{body}</p>{next && <p className="blind-next">{next}</p>}</div>
  </div>;
}

/** The blind-test scores, each with the range its true score is likely in. A next version is also shown beside the one it would replace. */
export function BlindTestScores({ model, base, cases, name = t('build.trained'), compared }: { model: BlindTestSide; base: BlindTestSide; cases: number; name?: string; compared?: BlindTestSide & { name: string } }) {
  const sides: [string, 'model' | 'compared' | 'base', BlindTestSide][] = [[name, 'model', model], ...(compared ? [[compared.name, 'compared', compared] as [string, 'compared', BlindTestSide]] : []), [t('build.base'), 'base', base]];
  return <dl className="blind-scores">
    {sides.map(([label, which, side]) => <div key={which} data-side={which}>
      <dt>{label}</dt>
      <dd><strong>{percent(side.score)}</strong> <span>{t('build.right', { passed: side.passed, cases })}</span></dd>
      {side.range && <dd className="blind-range">
        <span className="blind-track" aria-hidden="true">
          <span style={{ insetInlineStart: `${side.range.lower * 100}%`, inlineSize: `${(side.range.upper - side.range.lower) * 100}%` }} />
          <i style={{ insetInlineStart: `calc((100% - 3px) * ${side.score ?? 0})` }} />
        </span>
        <span>{t('build.range', { low: percent(side.range.lower), high: percent(side.range.upper) })}</span></dd>}
    </div>)}
  </dl>;
}

/** Who wrote the blind test, and what that means for the score. */
export function BlindTestAuthor({ author, counts }: { author: TestAuthor; counts?: { teacher: number; person: number } | null }) {
  return <p className="blind-author"><strong>{t('build.author')}</strong> {t(`build.author.${author}` as MessageKey, { teacher: counts?.teacher ?? 0, person: counts?.person ?? 0 })}</p>;
}
