import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import type { Plugin } from 'vite';
// @ts-ignore Node is supplied by the Vite runtime.
import { execFileSync } from 'node:child_process';
// @ts-ignore Node is supplied by the Vite runtime.
import { readFileSync } from 'node:fs';
const apiBuild = JSON.parse(process.env.MODELANVIL_BUILD_INFO_PATH ? readFileSync(process.env.MODELANVIL_BUILD_INFO_PATH, 'utf8') : execFileSync('python3', ['-m', 'modelanvil.build_info'], { cwd: new URL('..', import.meta.url), encoding: 'utf8' }));

declare const process: { env: Record<string, string | undefined> };

const apiTarget = process.env.VITE_API_URL || 'http://127.0.0.1:8000';
// The live teamwork channel (`manage.py live_server`) is a separate WebSocket server.
const liveTarget = process.env.VITE_LIVE_URL || 'http://127.0.0.1:8001';

/** `vite preview` answers with the headers of the real servers, so the browser tests run under the same rule for scripts. */
const pagePolicy: Plugin = {
  name: 'page-policy',
  configurePreviewServer(server) {
    const python = process.env.E2E_PYTHON || 'python3';
    const sent = JSON.parse(execFileSync(python, ['-m', 'modelanvil.core.page_policy'], { cwd: new URL('..', import.meta.url), encoding: 'utf8' }));
    server.middlewares.use((request, response, next) => {
      const headers: Record<string, string> = request.url?.split('?')[0] === '/frame.html' ? sent.frame : sent.app;
      for (const [name, value] of Object.entries(headers)) response.setHeader(name, value);
      next();
    });
  },
};

export default defineConfig({
  plugins: [react(), pagePolicy],
  define: { __API_BUILD__: JSON.stringify(apiBuild) },
  server: {
    proxy: {
      '/api/v1/live/socket': { target: liveTarget, ws: true, changeOrigin: false },
      '/api': {
        target: apiTarget,
        changeOrigin: false,
      },
      // Agent sign-in (OAuth) and the MCP endpoint, so agents can use the dev server's address.
      '/oauth': { target: apiTarget, changeOrigin: false },
      '/.well-known/oauth-': { target: apiTarget, changeOrigin: false },
      '/mcp': { target: apiTarget, changeOrigin: false },
    },
  },
});
