import type { SentCalls, SentRecord } from '../../api/model-builds';
import { getLocale, t, tp } from '../../i18n';

const time = (value: string) => new Date(value).toLocaleString(getLocale(), { dateStyle: 'medium', timeStyle: 'short' });

/** What a build sent outside this computer, from its own record. A build without one says so and never claims "nothing". */
export function SentOutside({ record, id, active }: { record?: SentRecord; id: string; active: boolean }) {
  const { state, calls, downloads } = record ?? { state: 'not_recorded', calls: [], downloads: [] };
  const targets = [...new Map(calls.map(row => [`${row.host} ${row.upstream_model}`, calls.filter(other => other.host === row.host && other.upstream_model === row.upstream_model)])).values()];
  return <section className="build-sent" aria-labelledby={`sent-${id}`}>
    <h4 id={`sent-${id}`}>{t('build.sent.title')}</h4>
    {state !== 'sent' && <p>{t(state === 'nothing' && active ? 'build.sent.nothingYet' : `build.sent.${state}`)}</p>}
    {targets.map(rows => <Target key={`${rows[0].host} ${rows[0].upstream_model}`} rows={rows} />)}
    {downloads.length > 0 && <>
      <h5>{t('build.sent.downloads')}</h5>
      <ul>{downloads.map(file => <li key={file.name}>{t('build.sent.download', { name: file.name, host: file.host })}</li>)}</ul>
    </>}
  </section>;
}

function Target({ rows }: { rows: SentCalls[] }) {
  const kinds = new Intl.ListFormat(getLocale(), { type: 'conjunction' }).format([...new Set(rows.flatMap(row => row.kinds))].map(kind => t(`build.sent.kind.${kind}`)));
  const first = rows.map(row => row.first_at).sort()[0], last = rows.map(row => row.last_at).sort().at(-1)!;
  return <div>
    <p><strong>{t('build.sent.to', { model: rows[0].model, host: rows[0].host })}</strong></p>
    <ul>{rows.map(row => <li key={row.purpose}>{t(`build.sent.${row.purpose}`)}: {[tp('build.sent.requests', row.calls),
      row.failed ? t('build.sent.failed', { count: row.failed }) : '', row.retries ? t('build.sent.retries', { count: row.retries }) : ''].filter(Boolean).join(', ')}</li>)}</ul>
    <p>{kinds && `${t('build.sent.kinds', { kinds })} `}{t('build.sent.times', { first: time(first), last: time(last) })}</p>
    <p className="muted">{t('build.sent.limits', { provider: rows[0].provider })}</p>
  </div>;
}
