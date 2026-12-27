import { ChevronDown } from 'lucide-react';
import { createElement, useEffect, useId, useState, type ComponentPropsWithRef, type HTMLAttributes, type ReactNode, type Ref } from 'react';

export type Tone = 'neutral' | 'info' | 'success' | 'caution' | 'error' | 'running';
type BoxProps = HTMLAttributes<HTMLElement> & { as?: 'section' | 'div' | 'article' | 'aside' | 'p'; ref?: Ref<HTMLElement> };

export function Card({ as: Element = 'section', tone = 'surface', padded, className, ...props }: BoxProps & { tone?: 'surface' | 'subtle' | 'accent'; padded?: boolean }) {
  return createElement(Element, { 'data-ui': 'card', 'data-tone': tone, 'data-padded': padded || undefined, ...props, className });
}

export function Notice({ as: Element = 'div', tone = 'neutral', className, ...props }: BoxProps & { tone?: Tone }) {
  return createElement(Element, { ...props, 'data-ui': 'notice', 'data-tone': tone, className });
}

export function Badge({ tone = 'neutral', className, ...props }: ComponentPropsWithRef<'span'> & { tone?: Tone }) {
  return <span {...props} data-ui="badge" data-tone={tone} className={className} />;
}

export function PageHeader({ title, description, actions, children, ...props }: Omit<ComponentPropsWithRef<'div'>, 'title'> & { title: ReactNode; description?: ReactNode; actions?: ReactNode }) {
  return <div data-ui="page-header" {...props}><div><h1>{title}</h1>{description && <p>{description}</p>}{children}</div>{actions}</div>;
}

const PHONE = '(max-width: 600px)';

/** True on a phone-width screen, where long pages fold their secondary sections away. */
export function usePhone(): boolean {
  const [phone, setPhone] = useState(() => typeof window !== 'undefined' && !!window.matchMedia?.(PHONE).matches);
  useEffect(() => {
    const query = window.matchMedia?.(PHONE);
    if (!query) return;
    const update = () => setPhone(query.matches);
    update(); query.addEventListener('change', update);
    return () => query.removeEventListener('change', update);
  }, []);
  return phone;
}

/** A heading that folds its content away on a phone: a button there, a plain heading elsewhere. */
function FoldingHeading({ level, id, title, fold, open, onToggle, bodyId }: { level: 2 | 3; id: string; title: ReactNode; fold: boolean; open: boolean; onToggle: () => void; bodyId: string }) {
  if (!fold) return createElement(`h${level}`, { id }, title);
  return createElement(`h${level}`, { id }, <button type="button" data-ui="fold-toggle" aria-expanded={open} aria-controls={bodyId} onClick={onToggle}>
    <span>{title}</span><ChevronDown size={16} aria-hidden="true" />
  </button>);
}

/**
 * A titled block of a page. `collapsible` folds it to its heading on a phone (closed until tapped),
 * so a long page reads as a list of sections there; wider screens always show it open.
 */
export function Section({ title, description, actions, level = 2, variant = 'plain', collapsible, id, children, ...props }: Omit<ComponentPropsWithRef<'section'>, 'title'> & {
  title: ReactNode; description?: ReactNode; actions?: ReactNode; level?: 2 | 3; variant?: 'plain' | 'card'; collapsible?: boolean;
}) {
  const generated = useId();
  const headingId = id ? `${id}-title` : generated;
  const phone = usePhone(), [open, setOpen] = useState(false);
  const fold = !!collapsible && phone, hidden = fold && !open;
  return <section data-ui="section" data-variant={variant} data-folded={hidden || undefined} id={id} aria-labelledby={headingId} {...props}>
    <header data-ui="section-header"><div><FoldingHeading level={level} id={headingId} title={title} fold={fold} open={open} onToggle={() => setOpen(v => !v)} bodyId={`${headingId}-body`} />{description && !hidden && <p>{description}</p>}</div>{actions && !hidden && <div data-ui="actions">{actions}</div>}</header>
    {collapsible ? <div id={`${headingId}-body`} data-ui="fold-body" hidden={hidden}>{children}</div> : children}
  </section>;
}

export function Divider(props: ComponentPropsWithRef<'hr'>) { return <hr data-ui="divider" {...props} />; }

export function StatRow(props: ComponentPropsWithRef<'div'>) { return <div data-ui="stat-row" role="list" {...props} />; }

export function Stat({ label, value, hint, tone, ...props }: ComponentPropsWithRef<'div'> & { label: ReactNode; value: ReactNode; hint?: ReactNode; tone?: 'neutral' | 'success' | 'caution' | 'error' }) {
  // A sentence such as "Not reported" is a placeholder, not a reading: show it quieter than a number.
  const placeholder = typeof value === 'string' && !/\d/.test(value);
  return <div data-ui="stat" data-tone={tone} role="listitem" {...props}><span data-ui="stat-label">{label}</span><strong data-ui="stat-value" data-placeholder={placeholder || undefined}>{value}</strong>{hint != null && <small>{hint}</small>}</div>;
}

/** `labels="narrow"` suits short labels in a narrow panel, leaving the room to the values. */
export function KeyValueList({ items, columns = 1, labels, ...props }: ComponentPropsWithRef<'dl'> & { items: { label: ReactNode; value: ReactNode; key?: string }[]; columns?: 1 | 2; labels?: 'narrow' }) {
  return <dl data-ui="kv" data-columns={columns} data-labels={labels} {...props}>{items.map((item, index) => <div key={item.key ?? index}><dt>{item.label}</dt><dd>{item.value}</dd></div>)}</dl>;
}

/**
 * The page for one thing (a run, a model version, a dataset revision): its story in the main column and its facts in
 * a quiet properties panel, beside it from 1280px and above it on narrower screens.
 */
export function DetailLayout({ properties, children, ...props }: ComponentPropsWithRef<'div'> & { properties?: ReactNode }) {
  return <div data-ui="detail" {...props}>{properties}<div data-ui="detail-main">{children}</div></div>;
}

/** The facts about one thing, as label and value rows, for `DetailLayout`'s side panel. On a phone it folds to its title. */
export function PropertiesPanel({ title, items, footer, ...props }: ComponentPropsWithRef<'aside'> & { title: ReactNode; items: { label: ReactNode; value: ReactNode; key?: string }[]; footer?: ReactNode }) {
  const id = useId();
  const phone = usePhone(), [open, setOpen] = useState(false);
  const hidden = phone && !open;
  return <aside data-ui="properties" data-folded={hidden || undefined} aria-labelledby={id} {...props}>
    <FoldingHeading level={2} id={id} title={title} fold={phone} open={open} onToggle={() => setOpen(v => !v)} bodyId={`${id}-body`} />
    <div id={`${id}-body`} data-ui="fold-body" hidden={hidden}>
      <KeyValueList items={items} />
      {footer}
    </div>
  </aside>;
}

export function Toolbar({ label, actions, children, ...props }: ComponentPropsWithRef<'div'> & { label?: string; actions?: ReactNode }) {
  return <div data-ui="toolbar" role={label ? 'group' : undefined} aria-label={label} {...props}><div data-ui="toolbar-filters">{children}</div>{actions && <div data-ui="toolbar-actions">{actions}</div>}</div>;
}
