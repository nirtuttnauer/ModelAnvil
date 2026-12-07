import { useEffect, useState } from 'react';
import { Trophy } from 'lucide-react';
import { Badge, Disclosure, LinkButton, RecordTable, Section } from './ui';
import { EmptyState, Feedback } from './Feedback';
import { apiRequest, errorMessage } from '../api/client';
import { Arena, percent, ratingShare, record, rivalry } from '../api/arena';
import { arenaUpset } from '../api/delight';
import type { LocalModel } from '../api/inference';
import { SmallWinBanner, saveSmallWin } from './delight/Celebration';
import './arena-leaderboard.css';
import { useFunTitle } from './delight/useFun';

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
  return <Section title="Chat leaderboard" description="Built from your blind votes in Playground. Each vote moves an Elo rating; a tie or “neither” counts half for each side."
    actions={<LinkButton href="#chat">Compare models</LinkButton>}>
    {error ? <p className="error-text" role="alert">{error}</p> : !arena ? <Feedback state="loading" title="Loading votes…" />
      : !rows.length ? <EmptyState title={funTitle('No votes yet', 'fun.empty.arena')} description="In Playground, pick a second model under Compare with, send a prompt, and choose the better answer. Models appear here once you vote." action={<LinkButton href="#chat" variant="primary">Open Playground</LinkButton>} />
      : <>
        {upset && <SmallWinBanner id={`arena:${upset.small}:${upset.big}`} title={`${upset.small} beat ${upset.big} in blind votes`}
          detail={`Your fine-tuned model won ${percent(upset.score)} of ${upset.battles} head-to-head votes against a model that was not fine-tuned.`} />}
        <div className="table-scroll" tabIndex={0}><RecordTable className="arena-table">
          <thead><tr><th>Rank</th><th>Model</th><th>Rating</th><th>Win rate</th><th>Won–lost–tied</th><th>Votes</th></tr></thead>
          <tbody>{rows.map(row => <tr key={row.model} data-leader={row.rank === 1 || undefined}>
            <td><span className="arena-rank" data-rank={row.rank <= 3 ? row.rank : undefined}>{row.rank === 1 ? <Trophy size={14} aria-label="Leader" /> : row.rank}</span></td>
            <td><strong>{row.name}</strong>{row.provisional && <Badge tone="neutral" title={`Fewer than ${arena.method.provisional_below} votes`}>Provisional</Badge>}
              {rivalry(row) && <small className="arena-rivalry">{rivalry(row)}</small>}</td>
            <td><span className="arena-rating"><span className="arena-bar" aria-hidden="true"><span style={{ width: `${Math.round(ratingShare(row.rating, rows) * 100)}%` }} /></span><span>{row.rating}</span></span></td>
            <td>{percent(row.win_rate)}</td>
            <td className="arena-record">{record(row)}</td>
            <td>{row.battles}</td>
          </tr>)}</tbody>
        </RecordTable></div>
        <Disclosure summary="How ratings work" variant="quiet"><p className="muted">{arena.votes} {arena.votes === 1 ? 'vote' : 'votes'} replayed in the order you cast them. Every model starts at {arena.method.start} and each vote moves up to {arena.method.k} points, more when an underdog wins. These are informal preferences, not qualified human feedback; send a comparison to independent review for that.</p></Disclosure>
      </>}
  </Section>;
}
