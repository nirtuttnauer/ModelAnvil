import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { Button, Notice } from '../ui';
import { SegmentedControl, announce } from '../primitives';
import { loadChoice, saveChoice, type Preferences } from '../../api/advanced-tools';
import { errorMessage } from '../../api/client';
import { readRecentPages } from './command-palette';
import { t } from '../../i18n';

export interface AdvancedToolsState {
  /** null until the saved choice has loaded. */
  on: boolean | null;
  error: string;
  change(on: boolean): void;
}
export const AdvancedTools = createContext<AdvancedToolsState>({ on: null, error: '', change: () => {} });
/** Whether to show what belongs to the Advanced tools. Unknown counts as no. */
export const useShowsAdvanced = () => useContext(AdvancedTools).on === true;

/** This person's choice about the Advanced tools. Changing it takes effect at once and is saved behind it. */
export function useAdvancedTools(token: string, advancedPages: readonly string[]): AdvancedToolsState {
  const [state, setState] = useState<{ token: string; on: boolean; savedIn: Preferences['saved_in'] } | null>(null);
  const [error, setError] = useState('');
  // Training was in everyone's menu and first-run path, so having opened it says nothing.
  const usedHere = useRef<boolean | null>(null);
  usedHere.current ??= readRecentPages().some(page => page !== 'Training' && advancedPages.includes(page));
  useEffect(() => {
    if (!token) return;
    const controller = new AbortController();
    setError('');
    loadChoice(token, !!usedHere.current, controller.signal)
      .then(choice => { if (!controller.signal.aborted) setState({ token, ...choice }); })
      // Without an answer the short menu stays, and the switch still works.
      .catch(() => { if (!controller.signal.aborted) setState({ token, on: false, savedIn: token === 'session' ? 'account' : 'browser' }); });
    return () => controller.abort();
  }, [token]);
  const current = state?.token === token ? state : null;
  const change = useCallback((on: boolean) => {
    if (!current || current.on === on) return;
    setState({ ...current, on }); setError('');
    announce(t(on ? 'advanced.nowOn' : 'advanced.nowOff'));
    saveChoice(token, current.savedIn, on).catch(e => { setState(value => value?.token === token ? current : value); setError(errorMessage(e)); });
  }, [current, token]);
  return { on: current ? current.on : null, error, change };
}

/** The switch in Settings. */
export function AdvancedToolsSwitch() {
  const { on, error, change } = useContext(AdvancedTools);
  if (on === null) return null;
  return <div className="theme-control"><span>{t('advanced.label')}</span>
    <SegmentedControl<'on' | 'off'> label={t('advanced.aria')} value={on ? 'on' : 'off'} onChange={value => change(value === 'on')} options={[
      { value: 'off', label: t('advanced.off') },
      { value: 'on', label: t('advanced.on') },
    ]} />
    {error && <p role="alert" className="muted">{error}</p>}
  </div>;
}

/** Someone followed a link to an Advanced page that their menu does not show: say so, and leave the choice to them. */
export function AdvancedToolsNotice({ page, onHome }: { page: string; onHome(): void }) {
  const { error, change } = useContext(AdvancedTools);
  return <Notice tone="info" className="notice advanced-notice">
    <span>{error || t('advanced.notice', { page })}</span>
    <span data-ui="actions"><Button type="button" size="sm" onClick={() => change(true)}>{t('advanced.show')}</Button>
      <Button type="button" size="sm" variant="quiet" onClick={onHome}>{t('advanced.backHome')}</Button></span>
  </Notice>;
}
