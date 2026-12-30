import { createContext } from 'react';
import { colorSlot, initials, type LivePeer, type LiveState } from '../../api/live';

/** Who is here, for a page that shows its own team. */
export const LiveContext = createContext<{ state: LiveState } | null>(null);

export function LiveAvatar({ peer, size = 'md' }: { peer: Pick<LivePeer, 'user' | 'name'>; size?: 'sm' | 'md' }) {
  // Initials are drawn by CSS from data-initials, so they never compete with the control's spoken name.
  return <span className="live-avatar" data-size={size} data-slot={colorSlot(peer.user)} data-initials={initials(peer.name)} aria-hidden="true" />;
}
