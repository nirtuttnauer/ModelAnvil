import { useState, type ReactNode } from 'react';
import { Lightbulb, X } from 'lucide-react';
import { Button } from '../ui';
import './context-tip.css';

const key = (id: string) => `modelanvil_tip_${id}`;
function dismissed(id: string): boolean { try { return localStorage.getItem(key(id)) === 'dismissed'; } catch { return false; } }

/** A one-line hint shown where it helps, until someone closes it. Closing is remembered on this device. */
export function ContextTip({ id, children }: { id: string; children: ReactNode }) {
  const [hidden, setHidden] = useState(() => dismissed(id));
  if (hidden) return null;
  return <aside className="context-tip" aria-label="Tip">
    <Lightbulb size={16} aria-hidden="true" className="context-tip-icon" />
    <p>{children}</p>
    <Button type="button" variant="quiet" size="sm" icon aria-label="Dismiss tip" title="Dismiss tip" onClick={() => { try { localStorage.setItem(key(id), 'dismissed'); } catch { /* storage blocked */ } setHidden(true); }}><X size={14} aria-hidden="true" /></Button>
  </aside>;
}
