// Model-written HTML and SVG can be previewed, but only inside a sandboxed frame:
// scripts run in an opaque origin (no cookies, storage or parent access) and the
// content security policy blocks every network request, so nothing leaves the page.

export type PreviewKind = 'html' | 'svg';

export function previewKind(language: string, code: string): PreviewKind | null {
  const lang = language.toLowerCase(); const head = code.trimStart().slice(0, 200).toLowerCase();
  if (lang === 'svg' || ((lang === 'xml' || lang === 'code' || lang === 'image/svg+xml') && /^(<\?xml[^>]*>\s*)?<svg[\s>]/.test(head))) return 'svg';
  if (lang === 'html' || lang === 'htm' || lang === 'xhtml') return 'html';
  return null;
}

export const PREVIEW_CSP = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:";

export function previewDocument(kind: PreviewKind, code: string, token: string): string {
  const meta = `<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${PREVIEW_CSP}">`;
  // Reports the content height so the frame can fit it; the token ties messages to this frame.
  const sizer = `<script>(function(){var t=${JSON.stringify(token)};function s(){parent.postMessage({modelanvilPreview:t,height:Math.ceil(document.documentElement.scrollHeight)},'*')}addEventListener('load',s);new ResizeObserver(s).observe(document.documentElement);setTimeout(s,50)})()</script>`;
  if (kind === 'svg') {
    return `<!doctype html><html><head>${meta}<style>html,body{margin:0;padding:12px;box-sizing:border-box;background:#fff}svg{display:block;max-width:100%;height:auto;margin:0 auto}</style></head><body>${code}${sizer}</body></html>`;
  }
  const lower = code.toLowerCase();
  if (lower.includes('<head')) return code.replace(/<head([^>]*)>/i, `<head$1>${meta}`) + sizer;
  return `<!doctype html><html><head>${meta}<style>body{font-family:system-ui,sans-serif;margin:12px}</style></head><body>${code}${sizer}</body></html>`;
}

export function clampHeight(height: unknown, minimum = 120, maximum = 640): number | null {
  return typeof height === 'number' && Number.isFinite(height) ? Math.max(minimum, Math.min(maximum, Math.round(height))) : null;
}
