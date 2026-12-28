import { useRef, type RefObject } from 'react';

/**
 * HTML that a model or a plugin wrote, in a page of its own: no cookies, no storage, no network and no access to this page.
 * The server sends /frame.html with its own rule for scripts, because this page allows no scripts but the app's.
 */
export function IsolatedFrame({ html, title, className, height, frame }: {
  html: string; title: string; className: string; height: number; frame: RefObject<HTMLIFrameElement | null>;
}) {
  // The frame loads twice: first the empty page, then the document it was given. A new document needs a new frame.
  return <Frame key={html} html={html} title={title} className={className} height={height} frame={frame} />;
}

function Frame({ html, title, className, height, frame }: Parameters<typeof IsolatedFrame>[0]) {
  const given = useRef(false);
  return <iframe ref={frame} className={className} title={title} sandbox="allow-scripts" referrerPolicy="no-referrer" style={{ height }}
    src={`${import.meta.env.BASE_URL}frame.html`}
    onLoad={event => {
      if (given.current) return;
      given.current = true;
      event.currentTarget.contentWindow?.postMessage({ modelanvilDocument: html }, '*');
    }} />;
}
