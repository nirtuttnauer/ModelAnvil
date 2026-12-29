# What pages may load and run

The web app's pages run the app's own script files and talk to their own server. Everything else is refused by the browser. This page lists the rule, the reason for each exception, and how a browser stays signed in.

## The rule

`modelanvil/core/page_policy.py` holds it. The desktop app's server sends it with every answer. The self-hosted and the production server send the same from their `Caddyfile`, and `modelanvil/core/test_page_policy.py` fails when the three differ. `npm run preview` in `web/` sends it too, so the browser tests in `web/e2e` run under it. The development server (`npm run dev`) does not, because it adds scripts of its own.

| What | Allowed | Why |
| --- | --- | --- |
| Scripts | Files of the app | No screen needs more |
| Styles | Files of the app, and styles on elements | Charts, sizes and progress bars set them while the page runs |
| Pictures | Files of the app, `data:` and `blob:` | An attached picture is shown before it is sent |
| Sound | Files of the app, `data:` and `blob:` | Speech that was just made plays from memory |
| Fonts | Files of the app and `data:` | |
| Connections | This server | On the two Caddy servers the address of the live view is written out, because older versions of Safari do not count `wss:` as the same server |
| Frames | Pages of this server | Previews and plugin panels, below |
| Being shown inside another page | Never | |

## Previews and plugin panels

HTML that a model wrote, and a plugin's panel, need scripts of their own. They are shown in `/frame.html`, which has a different rule: scripts run, but in a page without an address of its own. It has no cookies and no storage, cannot read the app, and has no network. The app hands the HTML over once with a message (`web/src/components/shared/IsolatedFrame.tsx`). Use that component for any HTML the app did not write itself.

## How a browser stays signed in

- **An account** has a session cookie.
- **An API key** that someone connects is sent to the server once. The browser then keeps it in a cookie that scripts cannot read (`modelanvil/identity/browser_keys.py`), one cookie for each installation on a computer.
- **The desktop app** opens its window with an address that works once and sets the same cookie.

The page remembers only which sign-in it uses: `session`, or `key:` and a workspace id. It names that workspace in the `X-Workspace` header, so two tabs can show two workspaces. Each tab remembers its own workspace and project through a reload, and a new tab starts with the latest choice. A tab whose workspace was disconnected in another tab moves to a connected one and says so. `/api/v1/accounts/status/` lists every workspace the browser is connected to, without the keys, so the Organization menu offers them all. A request that changes something with a cookie also needs the CSRF token. Apps, agents and scripts send their key in the `Authorization` header as before.

A browser that was connected before this version hands its key over at the first visit, and stays signed in.

## When you add something

- A new screen needs nothing if it loads only files of the app and calls its own API.
- Do not add an address or `'unsafe-inline'` for scripts to the rule. Serve the file with the app instead.
- A server with its own web server in front should send the same headers. Copy them from `deploy/production/Caddyfile`, with the separate rule for `/frame.html`.
- To see what a change would block before it does, send the header as `Content-Security-Policy-Report-Only` and read the browser's console.

## How it was measured

On 2026-12-28 the rule ran in report-only mode on all three servers. A browser opened the 25 screens, every fold on them, four plugin panels, an HTML and an SVG preview, the live view, the settings and sign-out. Nothing of the app's was reported. The same walk then ran with the rule switched on.
