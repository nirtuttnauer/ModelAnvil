import { t } from '../../i18n/index.ts';
import { Button, SegmentedControl } from '../ui';
import { Children, isValidElement, useEffect, useId, useRef, useState, type ComponentProps, type ReactNode } from 'react';
import { Check, Code2, Copy, Eye } from 'lucide-react';
import { clampHeight, previewDocument, previewKind, type PreviewKind } from '../../api/response-preview';
import Markdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { structuredResponse } from '../../api/response-content';
import { IsolatedFrame } from './IsolatedFrame';
import { DataInspector, TextContent } from './DataInspector';
import './markdown-response.css';

export function CopyResponseButton({ text, label = t('copy.response'), copied = label === t('copy.code') ? t('copy.code.done') : t('copy.response.done') }: { text: string; label?: string; copied?: string }) {
  const [result, setResult] = useState<{ text: string; status: 'copying' | 'copied' | 'failed' } | null>(null);
  const status = result?.text === text ? result.status : null;
  async function copy() {
    const value = text;
    setResult({ text: value, status: 'copying' });
    try {
      await navigator.clipboard.writeText(value);
      setResult({ text: value, status: 'copied' });
    } catch {
      setResult({ text: value, status: 'failed' });
    }
  }
  return <div className="response-copy">
    <Button type="button" aria-label={label} disabled={!text || result?.status === 'copying'} onClick={() => void copy()}>
      {status === 'copied' ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
      {label}
    </Button>
    <span role="status">{status === 'copied' ? copied : status === 'failed' ? t('copy.failed') : ''}</span>
  </div>;
}

const components: Components = {
  pre({ children }) {
    const child = Children.toArray(children)[0];
    const code = isValidElement<ComponentProps<'code'>>(child) ? child : null;
    const value = typeof code?.props.children === 'string' ? code.props.children.replace(/\n$/, '') : '';
    const language = code?.props.className?.replace(/^language-/, '') || t('answer.code');
    const kind = previewKind(language, value);
    if (kind) return <PreviewableCode kind={kind} language={language} value={value}>{children}</PreviewableCode>;
    return <div className="response-code-block">
      <div className="response-code-toolbar"><span>{language}</span><CopyResponseButton text={value} label={t('copy.code')} /></div>
      <pre tabIndex={0} aria-label={t('answer.codeBlock', { language })}>{children}</pre>
    </div>;
  },
  a({ href, children }) {
    return href ? <a href={href} target="_blank" rel="noopener noreferrer">{children}</a> : <span>{children}</span>;
  },
  // Model-generated images stay links instead of issuing remote requests automatically.
  img({ src, alt }) {
    return src ? <a href={src} target="_blank" rel="noopener noreferrer">{alt || t('answer.image')}</a> : <span>{alt || t('answer.image')}</span>;
  },
  table({ children }) {
    return <div className="response-table-scroll" tabIndex={0} role="region" aria-label={t('answer.table')}><table>{children}</table></div>;
  },
};

/** HTML or SVG code with a sandboxed live preview: no network, no cookies, no access to this page. */
function PreviewableCode({ kind, language, value, children }: { kind: PreviewKind; language: string; value: string; children: ReactNode }) {
  const [view, setView] = useState<'preview' | 'code'>('preview');
  const [height, setHeight] = useState(kind === 'svg' ? 200 : 260);
  const frame = useRef<HTMLIFrameElement>(null);
  const token = useId();
  useEffect(() => {
    function receive(event: MessageEvent) {
      if (event.source !== frame.current?.contentWindow || event.data?.modelanvilPreview !== token) return;
      const next = clampHeight(event.data.height); if (next) setHeight(next);
    }
    window.addEventListener('message', receive);
    return () => window.removeEventListener('message', receive);
  }, [token]);
  const label = kind === 'svg' ? 'SVG' : 'HTML';
  return <div className="response-code-block response-previewable" data-view={view}>
    <div className="response-code-toolbar">
      <SegmentedControl className="response-view-toggle" label={t('answer.view', { kind: label })} value={view} onChange={next => setView(next as "preview" | "code")}
        options={[{ value: 'preview', label: <><Eye size={14} aria-hidden="true" />{t('answer.preview')}</> }, { value: 'code', label: <><Code2 size={14} aria-hidden="true" />{language === t('answer.code') ? label : language}</> }]} />
      <CopyResponseButton text={value} label={t('copy.code')} />
    </div>
    {view === 'preview'
      ? <IsolatedFrame frame={frame} className="response-preview-frame" title={t('answer.previewTitle', { kind: label })} height={height} html={previewDocument(kind, value, token)} />
      : <pre tabIndex={0} aria-label={t('answer.codeBlock', { language })}>{children}</pre>}
    {view === 'preview' && <p className="response-preview-note">{t('answer.previewNote')}</p>}
  </div>;
}

export function MarkdownResponse({ text }: { text: string }) {
  return <div className="response-markdown"><Markdown remarkPlugins={[remarkGfm]} components={components}>{text}</Markdown></div>;
}

export function ChatResponseContent({ text, copyable = true }: { text: string | null | undefined; copyable?: boolean }) {
  const structured = structuredResponse(text, false);
  return <div className="response-content" dir="auto">
    {structured ? <DataInspector value={structured} /> : text ? <MarkdownResponse text={text} /> : <TextContent text={text} />}
    {text && copyable && <CopyResponseButton text={text} />}
  </div>;
}
