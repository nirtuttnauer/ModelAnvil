import { useEffect, useMemo, useRef, useState } from 'react';
import { Puzzle } from 'lucide-react';
import { errorMessage } from '../../api/client';
import { loadPanel, panelDocument, panelResize, pluginContributions, type Contributions, type PanelContent, type PanelPlacement } from '../../api/plugins';
import { IsolatedFrame } from '../shared/IsolatedFrame';
import { Badge, Notice } from '../ui';
import { t } from '../../i18n';
import './plugin-panels.css';

function currentTheme(): 'light' | 'dark' {
  return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
}

/**
 * One plugin panel in a sandboxed frame: `allow-scripts` only, so the panel has an opaque origin with no access to
 * this page, its storage or the API token, and its CSP blocks every network request.
 */
export function PluginPanelFrame({ token, plugin, panel, title, height: initialHeight, page }: {
  token: string; plugin: string; panel: string; title: string; height: number; page: PanelPlacement;
}) {
  const frame = useRef<HTMLIFrameElement>(null);
  const [content, setContent] = useState<PanelContent | null>(null);
  const [error, setError] = useState('');
  const [height, setHeight] = useState(initialHeight);

  useEffect(() => {
    const controller = new AbortController();
    loadPanel(token, plugin, panel, controller.signal).then(setContent).catch(e => {
      if (!controller.signal.aborted) setError(errorMessage(e));
    });
    return () => controller.abort();
  }, [token, plugin, panel]);

  const source = useMemo(() => content ? panelDocument(content.html, content.csp) : '', [content]);

  useEffect(() => {
    if (!content) return;
    const post = () => frame.current?.contentWindow?.postMessage({ type: 'modelanvil:context', theme: currentTheme(), page, plugin, version: content.version }, '*');
    const onMessage = (event: MessageEvent) => {
      if (event.source !== frame.current?.contentWindow) return;
      const next = panelResize(event.data);
      if (next !== null) setHeight(next);
    };
    const observer = new MutationObserver(post);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    const node = frame.current;
    node?.addEventListener('load', post);
    window.addEventListener('message', onMessage);
    return () => { observer.disconnect(); node?.removeEventListener('load', post); window.removeEventListener('message', onMessage); };
  }, [content, page, plugin]);

  if (error) return <Notice tone="error" role="alert">{title}: {error}</Notice>;
  if (!content) return <p className="plugin-panel-loading" role="status">{t('panel.loading', { title })}</p>;
  return <IsolatedFrame frame={frame} className="plugin-panel-frame" title={t('panel.frame', { title })} html={source} height={height} />;
}

/** Every enabled plugin panel for one page. Renders nothing when no plugin adds a panel here. */
export function PluginPanels({ token, placement, contributions }: { token: string; placement: PanelPlacement; contributions?: Contributions | null }) {
  const [loaded, setLoaded] = useState<Contributions | null>(null);
  useEffect(() => {
    if (contributions !== undefined) return;
    let live = true;
    pluginContributions(token).then(value => { if (live) setLoaded(value); }).catch(() => { if (live) setLoaded(null); });
    return () => { live = false; };
  }, [token, contributions]);
  const panels = ((contributions !== undefined ? contributions : loaded)?.panels ?? []).filter(panel => panel.placement === placement);
  if (!panels.length) return null;
  return <div className="plugin-panels" data-placement={placement}>
    {panels.map(panel => <section key={`${panel.plugin}/${panel.id}`} className="plugin-panel" aria-label={panel.title}>
      <header>
        <h2><Puzzle size={16} aria-hidden="true" />{panel.title}</h2>
        <Badge tone="neutral" title={t('panel.from', { plugin: panel.plugin_name, version: String(panel.version) })}>{panel.plugin_name}</Badge>
      </header>
      <PluginPanelFrame token={token} plugin={panel.plugin} panel={panel.id} title={panel.title} height={panel.height} page={placement} />
    </section>)}
  </div>;
}
