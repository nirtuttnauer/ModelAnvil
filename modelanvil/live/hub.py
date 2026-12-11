"""The live channel: presence, cursors and change events between teammates' browsers.

A small ASGI WebSocket app (no extra framework) served by ``manage.py live_server``
next to the normal API. Each project is a room. A browser joins with a ticket
from ``POST /api/v1/live/ticket/`` and then:

* tells the room which page it is on, where its pointer is, what it clicked and
  which field it is editing;
* hears the same from everyone else in the room;
* hears ``change`` events whenever a teammate's write succeeds through the API
  (the hub tails :class:`~modelanvil.live.models.LiveChange`), so open screens
  refresh themselves.

Nothing sent over the socket changes data. Every change still goes through the
normal API and its role checks, so viewers stay read-only.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import parse_qs, urlsplit

from asgiref.sync import sync_to_async
from django.conf import settings

from modelanvil.live.identity import TICKET_MAX_AGE, Person, read_ticket

log = logging.getLogger("modelanvil.live")

SOCKET_PATH = "/api/v1/live/socket/"
MAX_MESSAGE = 2048
MAX_ROOM = 200
QUEUE_LIMIT = 512
# Token bucket per connection: pointer moves come at most ~30 a second.
RATE = 60.0
BURST = 120.0
TAIL_INTERVAL = 0.25
REVALIDATE_INTERVAL = 30.0
PAGE_LEN = 80
FIELD_LEN = 120

# Close codes the web app understands.
CLOSE_TICKET = 4401   # missing, expired, reused or forged ticket: get a new one
CLOSE_REVOKED = 4403  # access was removed: stop
CLOSE_FULL = 4429     # the room is full: retry later

Send = Callable[[dict], Awaitable[None]]
Receive = Callable[[], Awaitable[dict]]


def _clip(value: Any, limit: int) -> Optional[str]:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value[:limit] if value else None


def _unit(value: Any, low: float, high: float) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or not low <= number <= high:  # NaN or out of range
        return None
    return round(number, 4)


@dataclass(eq=False)
class Connection:
    id: str
    person: Person
    queue: "asyncio.Queue[Optional[str]]" = field(default_factory=lambda: asyncio.Queue(QUEUE_LIMIT))
    page: Optional[str] = None
    title: Optional[str] = None
    cursor: Optional[dict] = None
    focus: Optional[str] = None
    tokens: float = BURST
    stamp: float = field(default_factory=time.monotonic)
    closing: Optional[int] = None

    @property
    def room(self) -> tuple[str, Optional[str]]:
        return (self.person.tenant_id, self.person.project_id)

    def snapshot(self) -> dict:
        return {"id": self.id, **self.person.public(), "page": self.page, "title": self.title,
                "cursor": self.cursor, "focus": self.focus}

    def allow(self) -> bool:
        now = time.monotonic()
        self.tokens = min(BURST, self.tokens + (now - self.stamp) * RATE)
        self.stamp = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True

    def push(self, message: dict, *, droppable: bool = False) -> None:
        if self.closing is not None:
            return
        text = json.dumps(message, separators=(",", ":"))
        try:
            self.queue.put_nowait(text)
        except asyncio.QueueFull:
            if not droppable:
                # Too far behind to catch up: drop it; the browser reconnects and gets a fresh snapshot.
                self.close(1013)

    def close(self, code: int) -> None:
        if self.closing is None:
            self.closing = code
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                # The writer must still wake up and close: what is queued is stale once we are closing.
                while True:
                    try:
                        self.queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                self.queue.put_nowait(None)


class Hub:
    def __init__(self) -> None:
        self.rooms: dict[tuple[str, Optional[str]], dict[str, Connection]] = {}
        self.used_tickets: dict[str, float] = {}
        self.ids = itertools.count(1)
        self.last_change: Optional[int] = None
        self.background: Optional[asyncio.Task] = None

    # Membership -----------------------------------------------------------
    def join(self, person: Person) -> Optional[Connection]:
        room = self.rooms.setdefault((person.tenant_id, person.project_id), {})
        if len(room) >= MAX_ROOM:
            return None
        conn = Connection(id=f"c{next(self.ids)}", person=person)
        room[conn.id] = conn
        return conn

    def leave(self, conn: Connection) -> None:
        room = self.rooms.get(conn.room)
        if room is None or room.pop(conn.id, None) is None:
            return
        if not room:
            self.rooms.pop(conn.room, None)
        self.broadcast(conn, {"t": "leave", "id": conn.id})

    def peers(self, conn: Connection) -> list[Connection]:
        return [other for other in self.rooms.get(conn.room, {}).values() if other is not conn]

    def broadcast(self, sender: Connection, message: dict, *, droppable: bool = False) -> None:
        for other in self.peers(sender):
            other.push(message, droppable=droppable)

    def spend_ticket(self, person: Person) -> bool:
        now = time.monotonic()
        for nonce, expires in list(self.used_tickets.items()):
            if expires < now:
                del self.used_tickets[nonce]
        if not person.nonce or person.nonce in self.used_tickets:
            return False
        self.used_tickets[person.nonce] = now + TICKET_MAX_AGE + 5
        return True

    # Messages from a browser ----------------------------------------------
    def handle(self, conn: Connection, raw: str) -> None:
        if len(raw) > MAX_MESSAGE or not conn.allow():
            return
        try:
            message = json.loads(raw)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        kind = message.get("t")
        if kind == "state":
            conn.page = _clip(message.get("page"), PAGE_LEN)
            conn.title = _clip(message.get("title"), PAGE_LEN)
            conn.cursor = None
            conn.focus = None
            self.broadcast(conn, {"t": "state", "id": conn.id, "page": conn.page, "title": conn.title})
        elif kind == "cursor":
            x, y = _unit(message.get("x"), 0, 1), _unit(message.get("y"), 0, 100000)
            conn.cursor = {"x": x, "y": y} if x is not None and y is not None else None
            self.broadcast(conn, {"t": "cursor", "id": conn.id, "page": conn.page, **(conn.cursor or {"x": None, "y": None})},
                           droppable=True)
        elif kind == "click":
            x, y = _unit(message.get("x"), 0, 1), _unit(message.get("y"), 0, 100000)
            if x is not None and y is not None:
                self.broadcast(conn, {"t": "click", "id": conn.id, "page": conn.page, "x": x, "y": y}, droppable=True)
        elif kind == "focus":
            conn.focus = _clip(message.get("field"), FIELD_LEN)
            self.broadcast(conn, {"t": "focus", "id": conn.id, "page": conn.page, "field": conn.focus})
        elif kind == "ping":
            conn.push({"t": "pong"}, droppable=True)

    # Change events --------------------------------------------------------
    def deliver_change(self, change: dict) -> None:
        tenant, project = change["tenant"], change["project"]
        event = {"t": "change", "resource": change["resource"], "method": change["method"],
                 "actor": {"user": change["user"], "name": change["name"]}, "at": change["at"]}
        for (room_tenant, room_project), room in self.rooms.items():
            if room_tenant != tenant or (project is not None and room_project != project):
                continue
            for conn in room.values():
                if conn.person.key_id != change["key"]:
                    conn.push(event)

    def ensure_background(self) -> None:
        if self.background is None or self.background.done():
            self.background = asyncio.get_running_loop().create_task(self.run_background())

    async def run_background(self) -> None:
        last_check = time.monotonic()
        while True:
            try:
                for change in await sync_to_async(fetch_changes)(self):
                    self.deliver_change(change)
                if time.monotonic() - last_check >= REVALIDATE_INTERVAL:
                    last_check = time.monotonic()
                    await self.revalidate()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - keep the room alive through a database blip
                log.warning("live background step failed", exc_info=True)
                await asyncio.sleep(2)
            await asyncio.sleep(TAIL_INTERVAL)

    async def revalidate(self) -> None:
        conns = [conn for room in self.rooms.values() for conn in room.values()]
        if not conns:
            return
        allowed = await sync_to_async(still_allowed)({(c.person.key_id, c.person.tenant_id) for c in conns})
        for conn in conns:
            if (conn.person.key_id, conn.person.tenant_id) not in allowed:
                conn.close(CLOSE_REVOKED)


def fetch_changes(hub: Hub) -> list[dict]:
    from modelanvil.live.models import LiveChange

    if hub.last_change is None:
        latest = LiveChange.objects.order_by("-id").values_list("id", flat=True).first()
        hub.last_change = latest or 0
        return []
    rows = list(LiveChange.objects.filter(id__gt=hub.last_change).order_by("id")[:200])
    if rows:
        hub.last_change = rows[-1].id
    return [{"tenant": str(row.tenant_id), "project": str(row.project_id) if row.project_id else None,
             "key": str(row.actor_key_id) if row.actor_key_id else None, "user": row.actor_user_id,
             "name": row.actor_name, "method": row.method, "resource": row.resource,
             "at": row.created_at.isoformat()} for row in rows]


def still_allowed(pairs: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """The (key, tenant) pairs whose key, workspace and membership are all still live."""
    from modelanvil.identity.models import ApiKey, Membership

    keys = ApiKey.objects.select_related("tenant").filter(pk__in={key for key, _ in pairs})
    allowed = set()
    for key in keys:
        if not key.is_active or key.is_expired() or not key.tenant.is_active():
            continue
        if key.created_by_id and not Membership.objects.filter(
                tenant_id=key.tenant_id, user_id=key.created_by_id, user__is_active=True).exists():
            continue
        allowed.add((str(key.pk), str(key.tenant_id)))
    return allowed


hub = Hub()


def _origin_allowed(scope: dict) -> bool:
    headers = {name.decode("latin-1").lower(): value.decode("latin-1") for name, value in scope.get("headers") or []}
    origin = headers.get("origin")
    if not origin:
        return True  # not a browser; the ticket still has to be valid
    parsed = urlsplit(origin)
    if parsed.netloc and parsed.netloc == headers.get("host"):
        return True
    allowed = set(getattr(settings, "CORS_ALLOWED_ORIGINS", []) or [])
    public = getattr(settings, "MODELANVIL_PUBLIC_ORIGIN", "") or ""
    if public:
        allowed.add(public.rstrip("/"))
    return origin.rstrip("/") in allowed


async def live_app(scope: dict, receive: Receive, send: Send) -> None:
    if scope.get("path") != SOCKET_PATH or not getattr(settings, "MODELANVIL_LIVE_ENABLED", True):
        await receive()
        await send({"type": "websocket.close", "code": 1008})
        return
    event = await receive()
    if event.get("type") != "websocket.connect":
        return
    if not _origin_allowed(scope):
        await send({"type": "websocket.close", "code": 1008})
        return
    query = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
    person = read_ticket((query.get("ticket") or [""])[0])
    await send({"type": "websocket.accept"})
    if person is None or not hub.spend_ticket(person):
        await send({"type": "websocket.close", "code": CLOSE_TICKET})
        return
    conn = hub.join(person)
    if conn is None:
        await send({"type": "websocket.close", "code": CLOSE_FULL})
        return
    hub.ensure_background()
    conn.push({"t": "welcome", "you": conn.snapshot(), "peers": [peer.snapshot() for peer in hub.peers(conn)]})
    hub.broadcast(conn, {"t": "join", "peer": conn.snapshot()})

    async def writer() -> None:
        while True:
            text = await conn.queue.get()
            if text is None:
                await send({"type": "websocket.close", "code": conn.closing or 1000})
                return
            await send({"type": "websocket.send", "text": text})

    write_task = asyncio.create_task(writer())
    try:
        while not write_task.done():
            receive_task = asyncio.ensure_future(receive())
            done, _ = await asyncio.wait({receive_task, write_task}, return_when=asyncio.FIRST_COMPLETED)
            if receive_task not in done:
                receive_task.cancel()
                break
            message = receive_task.result()
            if message["type"] == "websocket.disconnect":
                break
            if message["type"] == "websocket.receive":
                hub.handle(conn, message.get("text") or "")
    except Exception:  # noqa: BLE001 - a broken socket only ends this one connection
        log.debug("live connection ended", exc_info=True)
    finally:
        hub.leave(conn)
        if not write_task.done():
            write_task.cancel()
