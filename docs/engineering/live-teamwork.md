# Live teamwork

Teammates in the same project see each other on screen as they work: who is
here and on which page, each person's cursor and clicks, which field someone is
typing in, and every change a teammate makes, which refreshes the open page.

## How it works

```
browser ──POST /api/v1/live/ticket/──▶ API (Django, gunicorn)        writes ──▶ LiveChange rows
browser ◀──────── WebSocket /api/v1/live/socket/ ────────▶ live server (manage.py live_server)
                                                              └── tails LiveChange, fans out
```

1. **Ticket.** The web app asks the normal API for a ticket. It is an ordinary
   authenticated call (API key or session cookie with CSRF), so it needs a valid
   workspace membership. The ticket is signed with the instance secret, names one
   workspace and project, the person's name and role, lives 60 seconds and is
   accepted once (`modelanvil/live/identity.py`).
2. **Socket.** The browser opens `/api/v1/live/socket/?ticket=…`. The live server
   (`modelanvil/live/hub.py`, a plain ASGI WebSocket app run by uvicorn) checks the
   ticket and the `Origin` header, then puts the connection in the project's room.
3. **Presence, cursors, clicks, focus.** Each browser sends its page, pointer
   (x as a share of the content width from the start edge, so left-to-right and
   right-to-left screens agree; y in pixels from the top of the content), clicks
   and the focused field (by stable id, name or label, never React's generated
   ids). The hub relays them to the rest of the room. Messages are capped at 2 KB
   and rate-limited per connection; field values are never sent.
4. **Changes.** `LiveChangeMiddleware` records every successful API write as a
   `LiveChange` row: workspace, project, who, method and the API collection name
   (for example `datasets`), never ids or bodies. The hub tails the table every
   250 ms and tells everyone else in that project (workspace-wide changes go to
   every project). Their open page re-fetches; if they are typing, it waits until
   they leave the field. Rows older than an hour are pruned.
5. **Access changes.** Every 30 seconds the hub re-checks each connection's key,
   workspace and membership, and closes the socket (code 4403) for anyone removed.

## Roles

Nothing sent over the socket changes data. Every change still goes through the
API and its role checks, so viewers stay read-only (`test_viewer_read_only.py`
still walks every route). Any teammate, viewers included, can get a ticket: being
read-only does not make you invisible.

## Running it

| Where | How |
|---|---|
| Development | `python manage.py live_server` (port 8001). Vite proxies `/api/v1/live/socket` there; override with `VITE_LIVE_URL`. |
| End-to-end tests | `scripts/e2e_server.py` starts it on the API port + 2. `web/e2e/live.spec.ts` runs an owner and a viewer in two separate browser processes. |
| Production and self-host compose | The `live` service; Caddy routes `/api/v1/live/socket/*` to `live:8001`. Run exactly one: one process holds every room. |
| Desktop app | Off (`MODELANVIL_LIVE=0`); a desktop workspace has one person. |

`MODELANVIL_LIVE=0` turns the feature off anywhere: the ticket endpoint answers
`{"enabled": false}`, the web app shows nothing, and writes are not recorded.

## Limits

- One live server per instance. Several would each see only their own rooms; a
  shared bus would be needed to scale out.
- The web app refreshes the whole open page on a teammate's change. It does not
  merge two people typing into the same form; the last save wins, as before.
