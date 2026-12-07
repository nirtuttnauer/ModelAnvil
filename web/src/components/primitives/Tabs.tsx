import type { ComponentPropsWithRef, KeyboardEvent } from 'react';
import { Button } from './Button';
import { tabKeyTarget } from './keyboard';

export function Tab(props: ComponentPropsWithRef<'button'>) {
  return <Button type="button" {...props} role="tab" data-ui="tab" />;
}

export function TabList({ label, onKeyDown, ...props }: ComponentPropsWithRef<'div'> & { label: string }) {
  function move(event: KeyboardEvent<HTMLDivElement>) {
    onKeyDown?.(event);
    if (event.defaultPrevented) return;
    const tabs = [...event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not(:disabled)')];
    const index = tabs.indexOf(event.target as HTMLButtonElement);
    if (index < 0) return;
    const next = tabKeyTarget(event.key, index, tabs.length, getComputedStyle(event.currentTarget).direction === 'rtl');
    if (next === null) return;
    event.preventDefault();
    tabs[next].focus();
    tabs[next].click();
  }
  return <div role="tablist" aria-label={label} data-ui="tabs" onKeyDown={move} {...props} />;
}
