import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
// @ts-ignore Node is supplied by the Vite runtime.
import { execFileSync } from 'node:child_process';
// @ts-ignore Node is supplied by the Vite runtime.
import { readFileSync } from 'node:fs';
const apiBuild = JSON.parse(process.env.MODELANVIL_BUILD_INFO_PATH ? readFileSync(process.env.MODELANVIL_BUILD_INFO_PATH, 'utf8') : execFileSync('python3', ['-m', 'modelanvil.build_info'], { cwd: new URL('..', import.meta.url), encoding: 'utf8' }));

declare const process: { env: Record<string, string | undefined> };

const apiTarget = process.env.VITE_API_URL || 'http://127.0.0.1:8000';
// The live teamwork channel (`manage.py live_server`) is a separate WebSocket server.
const liveTarget = process.env.VITE_LIVE_URL || 'http://127.0.0.1:8001';

export default defineConfig({
  plugins: [react()],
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
