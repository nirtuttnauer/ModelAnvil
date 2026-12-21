import { useEffect } from 'react';
import { Dialog } from '../ui';
import { t } from '../../i18n';

const isMac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
/** The key held with Enter or K: ⌘ on Apple devices, Ctrl elsewhere. */
export const modifierKey = isMac ? '⌘' : 'Ctrl';

/** Keys joined by + are pressed together; keys joined by "or" are alternatives. */
function shortcutGroups(): { title: string; items: [keys: string[], action: string, either?: boolean][] }[] {
  return [
    { title: t('shortcuts.anywhere'), items: [
      [[modifierKey, 'K'], t('shortcuts.goTo')],
      [['?'], t('shortcuts.show')],
      [['Esc'], t('shortcuts.close')],
      [['Tab'], t('shortcuts.next')],
    ] },
    { title: t('shortcuts.playground'), items: [
      [['Enter'], t('shortcuts.send')],
      [['Shift', 'Enter'], t('shortcuts.newLine')],
    ] },
    { title: t('nav.annotation'), items: [
      [['1–9'], t('shortcuts.chooseLabel')],
      [[modifierKey, 'Enter'], t('shortcuts.saveLabel')],
      [['Alt', '←'], t('shortcuts.previousSample')],
      [['Alt', '→'], t('shortcuts.nextSample')],
    ] },
    { title: t('shortcuts.tabs'), items: [
      [['←', '→'], t('shortcuts.moveTabs'), true],
      [['Home', 'End'], t('shortcuts.firstLast'), true],
    ] },
  ];
}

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
  return <Dialog title={t('shortcuts.title')} description={t('shortcuts.description')} open={open} onClose={() => onOpenChange(false)} className="keyboard-shortcuts">
    {shortcutGroups().map((group, groupIndex) => <section key={groupIndex} aria-labelledby={`shortcuts-${groupIndex}`}>
      <h3 id={`shortcuts-${groupIndex}`}>{group.title}</h3>
      <dl>{group.items.map(([keys, action, either]) => <div key={action}>
        <dt>{keys.map((key, index) => <span key={key}>{index > 0 && <span> {either ? t('shortcuts.or') : '+'} </span>}<kbd>{key}</kbd></span>)}</dt>
        <dd>{action}</dd>
      </div>)}</dl>
    </section>)}
  </Dialog>;
}
