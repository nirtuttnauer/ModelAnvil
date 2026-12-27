import type { ComponentPropsWithRef, ReactNode } from 'react';
import { Activity, Blocks, Bot, Box, CircleAlert, Cpu, Database, FlaskConical, Flame, Inbox, LoaderCircle, MessageSquare, Rocket, ScrollText, SearchX, ShieldCheck, Tags, Wallet, Workflow, type LucideIcon } from 'lucide-react';

/** What a list holds. Each kind of item has its own empty picture, so an empty page says what will appear there. */
export type EmptyKind = 'runs' | 'models' | 'datasets' | 'evaluations' | 'releases' | 'endpoints' | 'logs' | 'audit' | 'failures' | 'plugins' | 'workers' | 'jobs' | 'chat' | 'annotations' | 'budgets' | 'sources' | 'search';
const EMPTY_ICONS: Record<EmptyKind, LucideIcon> = {
  runs: Flame, models: Box, datasets: Database, evaluations: FlaskConical, releases: Rocket, endpoints: Activity, logs: ScrollText,
  audit: ShieldCheck, failures: Inbox, plugins: Blocks, workers: Cpu, jobs: Workflow, chat: MessageSquare, annotations: Tags,
  budgets: Wallet, sources: Bot, search: SearchX,
};

type FeedbackProps = Omit<ComponentPropsWithRef<'div'>, 'title'> & {
  state: 'loading' | 'empty' | 'error';
  title: ReactNode;
  description?: ReactNode;
  action?: ReactNode;
  /** `centered` for an empty region that owns its space; `inline` (default) for a row inside content. */
  layout?: 'inline' | 'centered';
  /** For an empty state: the kind of item the list holds, which picks its picture. `search` is for "no match". */
  kind?: EmptyKind;
};

export function Feedback({ state, title, description, action, layout, kind, className, role, ...props }: FeedbackProps) {
  const Icon = state === 'loading' ? LoaderCircle : state === 'error' ? CircleAlert : EMPTY_ICONS[kind ?? 'failures'];
  return <div {...props} className={className} data-ui="feedback" data-state={state} data-layout={layout} data-kind={kind} role={role ?? (state === 'error' ? 'alert' : state === 'loading' ? 'status' : undefined)}>
    <Icon className={`feedback-icon${state === 'loading' ? ' feedback-spinner' : ''}`} size={20} aria-hidden="true" />
    <div className="feedback-content">
      <strong className="feedback-title">{title}</strong>
      {description && <p className="feedback-description">{description}</p>}
      {action && <div className="feedback-action">{action}</div>}
      {state === 'loading' && layout !== 'centered' && <div className="feedback-skeleton" aria-hidden="true"><span /><span /><span /></div>}
    </div>
  </div>;
}

/** Empty region: what will appear here (by `kind`), why it is empty, and the next action when there is one. */
export function EmptyState({ title, description, action, layout = 'inline', kind, ...props }: Omit<FeedbackProps, 'state'>) {
  return <Feedback state="empty" title={title} description={description} action={action} layout={layout} kind={kind} {...props} />;
}
