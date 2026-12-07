// Edited and regenerated turns keep earlier versions of the conversation. The active version
// lives in `messages`; the others are stored in configuration.branches, and branch_slot says
// where the active one sits in the full ordered list, so the order never shifts when switching.

import type { ChatMessage } from './inference';

export const MAX_BRANCHES = 8;
export interface BranchState { messages: ChatMessage[]; branches: ChatMessage[][]; slot: number }
export interface Variants { count: number; position: number; targets: number[] }

export function allVersions({ messages, branches, slot }: BranchState): ChatMessage[][] {
  const at = Math.max(0, Math.min(slot, branches.length));
  return [...branches.slice(0, at), messages, ...branches.slice(at)];
}

export function chooseVersion(state: BranchState, index: number): BranchState {
  const full = allVersions(state);
  if (index < 0 || index >= full.length) return state;
  return { messages: full[index], branches: full.filter((_, i) => i !== index), slot: index };
}

/** Make `next` the active version and keep the current one, dropping the oldest past the cap. */
export function addVersion(state: BranchState, next: ChatMessage[]): BranchState {
  let kept = allVersions(state).filter(version => version.length && !same(version, next));
  if (kept.length > MAX_BRANCHES) kept = kept.slice(kept.length - MAX_BRANCHES);
  return { messages: next, branches: kept, slot: kept.length };
}

function same(a: ChatMessage[], b: ChatMessage[]): boolean {
  return a.length === b.length && a.every((m, i) => m.role === b[i].role && m.content === b[i].content);
}

function samePrefix(a: ChatMessage[], b: ChatMessage[], length: number): boolean {
  if (a.length < length || b.length < length) return false;
  for (let i = 0; i < length; i++) if (a[i].role !== b[i].role || a[i].content !== b[i].content) return false;
  return true;
}

/** The distinct versions of message `index`, given the earlier messages stay the same. */
export function variantsAt(state: BranchState, index: number): Variants {
  const full = allVersions(state);
  const active = Math.max(0, Math.min(state.slot, state.branches.length));
  const seen = new Map<string, number>();
  for (let k = 0; k < full.length; k++) {
    const version = full[k];
    if (version.length <= index || !samePrefix(version, state.messages, index) || version[index].role !== state.messages[index]?.role) continue;
    const key = version[index].content;
    if (!seen.has(key) || k === active) seen.set(key, k);
  }
  const targets = [...seen.values()];
  const position = targets.indexOf(seen.get(state.messages[index]?.content ?? '') ?? -1);
  return { count: targets.length, position, targets };
}

export function readBranches(configuration: Record<string, unknown> | undefined): { branches: ChatMessage[][]; slot: number } {
  const raw = configuration?.branches;
  const branches = Array.isArray(raw) ? raw.filter((version): version is ChatMessage[] => Array.isArray(version)) : [];
  const slot = typeof configuration?.branch_slot === 'number' ? configuration.branch_slot : branches.length;
  return { branches, slot: Math.max(0, Math.min(slot, branches.length)) };
}
