import { CheckCircle2, XCircle } from 'lucide-react';
import { checkedAnswerHeadline, checkedAnswerProgress, percent, type CheckedAnswerRun } from '../../api/checked-rl';
import { LineChart } from '../shared/Charts';
import { MetricSummary, Notice } from '../ui';

/** How often the model's sampled answers pass the check, update by update. */
export function CheckedAnswers({ run }: { run: CheckedAnswerRun }) {
  const progress = checkedAnswerProgress(run);
  if (!progress) return null;
  return <section className="checked-answers" aria-label="Answers checked correct">
    <div className="checked-answers-head">
      <h3>Answers checked correct</h3>
      {progress.worker && <span className="checked-answers-flag">Experimental</span>}
    </div>
    <p>{checkedAnswerHeadline(progress)}</p>
    <div className="checked-answers-stats">
      <MetricSummary as="article" label="First update" value={percent(progress.first)} detail="Sampled answers that passed" />
      <MetricSummary as="article" label="Latest update" value={percent(progress.latest)} detail={`${progress.points.length} of ${run.total_steps} updates`} />
      {(progress.heldOutBefore != null || progress.heldOutAfter != null) && <MetricSummary as="article" label="Held-out questions"
        value={`${percent(progress.heldOutBefore)} → ${percent(progress.heldOutAfter)}`} detail="Before and after training" />}
    </div>
    {progress.points.length > 1 && <LineChart series={[{ name: 'Pass rate', points: progress.points }]} xLabel="Update" yLabel="Pass rate" formatX={n => Number.isInteger(n) ? String(n) : ''} />}
    {progress.answers.length > 0 && <div className="checked-answers-samples"><h4>Latest sampled answers</h4><ul>
      {progress.answers.map((item, index) => <li key={index} className={item.passed ? 'is-passed' : 'is-failed'}>
        {item.passed ? <CheckCircle2 size={16} aria-hidden="true" /> : <XCircle size={16} aria-hidden="true" />}
        <code>{item.answer.trim() || '(empty)'}</code><span>{item.passed ? 'Passed' : 'Failed'}</span>
      </li>)}</ul></div>}
    <Notice tone="info">Rewards come from checking each sampled answer against the correct answer, not from a learned reward model. A group where every answer scored the same teaches nothing, so pass rates near 0% or 100% stall learning.</Notice>
  </section>;
}
