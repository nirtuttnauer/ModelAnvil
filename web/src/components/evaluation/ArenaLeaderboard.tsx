import { useEffect, useState } from 'react';
import { Trophy } from 'lucide-react';
import { Badge, Disclosure, LinkButton, RecordTable, Section } from '../ui';
import { EmptyState, Feedback } from '../shared/Feedback';
import { apiRequest, errorMessage } from '../../api/client';
import { Arena, percent, ratingShare, record, rivalry } from '../../api/arena';
import { arenaUpset } from '../../api/delight';
import type { LocalModel } from '../../api/inference';
import { SmallWinBanner, saveSmallWin } from '../delight/Celebration';
import './arena-leaderboard.css';
import { useFunTitle } from '../delight/useFun';
import { t, tp } from '../../i18n';

/** Ranks models by the blind votes cast in Playground comparisons. */
export function ArenaLeaderboard({ token, refreshKey }: { token: string; refreshKey?: number }) {
  const funTitle = useFunTitle();
  const [arena, setArena] = useState<Arena | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const c = new AbortController(); setError('');
    apiRequest<Arena>('/api/v1/chat-comparisons/leaderboard/', token, { signal: c.signal })
      .then(value => { if (!c.signal.aborted) setArena(value); })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [token, refreshKey]);
  const [fineTuned, setFineTuned] = useState<Set<string>>(new Set());
  useEffect(() => {
    const c = new AbortController();
    apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal: c.signal })
      .then(value => { if (!c.signal.aborted) setFineTuned(new Set(value.data.filter(model => model.training_run_id).map(model => model.id))); })
      .catch(() => undefined);
    return () => c.abort();
  }, [token]);
  const rows = arena?.models || [];
  const upset = arenaUpset(rows, fineTuned);
  useEffect(() => { if (upset) saveSmallWin({ small: upset.small, big: upset.big, source: 'arena' }); }, [upset?.small, upset?.big]);
  return <Section title={t('arena.title')} description={t('arena.description')}
    actions={<LinkButton href="#chat">{t('arena.compare')}</LinkButton>}>
    {error ? <p className="error-text" role="alert">{error}</p> : !arena ? <Feedback state="loading" title={t('arena.loading')} />
      : !rows.length ? <EmptyState kind="evaluations" title={funTitle(t('arena.empty'), 'fun.empty.arena')} description={t('arena.emptyHint')} action={<LinkButton href="#chat" variant="primary">{t('arena.openPlayground')}</LinkButton>} />
      : <>
        {upset && <SmallWinBanner id={`arena:${upset.small}:${upset.big}`} title={t('arena.upset', { small: upset.small, big: upset.big })}
          detail={tp('arena.upsetDetail', upset.battles, { score: percent(upset.score) })} />}
        <div className="table-scroll" tabIndex={0}><RecordTable className="arena-table">
          <thead><tr><th>{t('arena.rank')}</th><th>{t('regress.model')}</th><th>{t('arena.rating')}</th><th>{t('arena.winRate')}</th><th>{t('arena.record')}</th><th>{t('arena.votes')}</th></tr></thead>
          <tbody>{rows.map(row => <tr key={row.model} data-leader={row.rank === 1 || undefined}>
            <td><span className="arena-rank" data-rank={row.rank <= 3 ? row.rank : undefined}>{row.rank === 1 ? <Trophy size={14} aria-label={t('arena.leader')} /> : row.rank}</span></td>
            <td><strong>{row.name}</strong>{row.provisional && <Badge tone="neutral" title={t('arena.fewer', { count: String(arena.method.provisional_below) })}>{t('arena.provisional')}</Badge>}
              {rivalry(row) && <small className="arena-rivalry">{rivalry(row)}</small>}</td>
            <td><span className="arena-rating"><span className="arena-bar" aria-hidden="true"><span style={{ width: `${Math.round(ratingShare(row.rating, rows) * 100)}%` }} /></span><span>{row.rating}</span></span></td>
            <td>{percent(row.win_rate)}</td>
            <td className="arena-record">{record(row)}</td>
            <td>{row.battles}</td>
          </tr>)}</tbody>
        </RecordTable></div>
        <Disclosure summary={t('arena.how')} variant="quiet"><p className="muted">{tp('arena.howBody', arena.votes, { start: String(arena.method.start), k: String(arena.method.k) })}</p></Disclosure>
      </>}
  </Section>;
}
