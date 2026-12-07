import { Database, ListChecks, Cpu, type LucideIcon } from 'lucide-react';

const steps: { title: string; body: string; icon: LucideIcon }[] = [
  { title: 'Choose model', body: 'A small pretrained model that fits this computer is picked for you, with its tokenizer and settings.', icon: Cpu },
  { title: 'Add examples', body: 'Upload chat, prompt/response or text examples. Duplicates are removed and related examples stay in the same split.', icon: Database },
  { title: 'Review plan', body: 'Check the model, data and training steps before you start. Progress and checkpoints appear under Current run.', icon: ListChecks },
];

/** Side guide for the three-step fine-tune flow; the current step is highlighted. */
export function GuidedTrainingAside({ current }: { current: number }) {
  return <aside className="training-guide" aria-label="How fine-tuning works">
    <h2>How fine-tuning works</h2>
    <ol>
      {steps.map(({ title, body, icon: Icon }, index) => <li key={title} className={index === current ? 'training-guide-current' : index < current ? 'training-guide-done' : undefined} aria-current={index === current ? 'step' : undefined}>
        <span className="training-guide-icon" aria-hidden="true"><Icon size={16} /></span>
        <div><strong>{title}</strong><p>{body}</p></div>
      </li>)}
    </ol>
  </aside>;
}
