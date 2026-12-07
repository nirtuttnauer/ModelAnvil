import { useEffect } from 'react';
import { Dialog } from './ui';

const isMac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

/** Keys joined by + are pressed together; keys joined by / are alternatives. */
const groups: { title: string; items: [keys: string[], action: string, either?: boolean][] }[] = [
  { title: 'Anywhere', items: [
    [[isMac ? '⌘' : 'Ctrl', 'K'], 'Go to a page'],
    [['?'], 'Show keyboard shortcuts'],
    [['Esc'], 'Close a dialog, menu or panel'],
    [['Tab'], 'Move to the next control'],
  ] },
  { title: 'Playground', items: [
    [['Enter'], 'Send the message'],
    [['Shift', 'Enter'], 'Start a new line'],
  ] },
  { title: 'Tabs and option groups', items: [
    [['←', '→'], 'Move between tabs', true],
    [['Home', 'End'], 'First or last tab', true],
  ] },
];

function typing(target: EventTarget | null) {
  const element = target as HTMLElement | null;
  return !!element && (element.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(element.tagName));
}

/** "?" opens a list of keyboard shortcuts, except while typing in a field. */
export function KeyboardShortcuts({ open, onOpenChange }: { open: boolean; onOpenChange(open: boolean): void }) {
  useEffect(() => {
    function keydown(event: KeyboardEvent) {
      if (event.key !== '?' || event.metaKey || event.ctrlKey || event.altKey || typing(event.target) || document.querySelector('dialog[open]')) return;
      event.preventDefault();
      onOpenChange(true);
    }
    window.addEventListener('keydown', keydown);
    return () => window.removeEventListener('keydown', keydown);
  }, [onOpenChange]);
  return <Dialog title="Keyboard shortcuts" description="Everything in ModelAnvil works from the keyboard." open={open} onClose={() => onOpenChange(false)} className="keyboard-shortcuts">
    {groups.map(group => <section key={group.title} aria-labelledby={`shortcuts-${group.title}`}>
      <h3 id={`shortcuts-${group.title}`}>{group.title}</h3>
      <dl>{group.items.map(([keys, action, either]) => <div key={action}>
        <dt>{keys.map((key, index) => <span key={key}>{index > 0 && <span> {either ? 'or' : '+'} </span>}<kbd>{key}</kbd></span>)}</dt>
        <dd>{action}</dd>
      </div>)}</dl>
    </section>)}
  </Dialog>;
}
