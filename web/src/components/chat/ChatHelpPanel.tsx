import { Lightbulb, X } from 'lucide-react';
import { helpTopics } from '../../api/chat-help';
import type { LocalModel } from '../../api/inference';
import { Button } from '../ui';

/** A persistent guide beside the Playground, like a workbench assistant panel. */
export function ChatHelpPanel({ model, onClose, id }: { model: LocalModel | undefined; onClose(): void; id?: string }) {
  const topics = helpTopics(model);
  return <aside id={id} className="chat-help" aria-label="Playground help">
    <header>
      <span className="chat-help-icon" aria-hidden="true"><Lightbulb size={16} /></span>
      <h2>{model ? 'Getting good replies' : 'Getting started'}</h2>
      <Button type="button" variant="quiet" icon aria-label="Close help" title="Close help" onClick={onClose}><X size={16} aria-hidden="true" /></Button>
    </header>
    <dl>
      {topics.map(topic => <div key={topic.id}>
        <dt>{topic.title}</dt>
        <dd>{topic.body}</dd>
      </div>)}
    </dl>
    <p className="muted">Shortcuts: <kbd>⌘K</kbd> to go anywhere, <kbd>?</kbd> for every shortcut, <kbd>Enter</kbd> to send.</p>
  </aside>;
}
