"""What the web app's pages may load and run. The desktop server sends these headers, and both Caddyfiles send the same ones.

Every address that is not this server is blocked, and so is every script that is not a file of the web app.
docs/engineering/page-policy.md gives the reason for each exception.
"""

APP = "; ".join((
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",  # React and the charts set styles on elements
    "img-src 'self' data: blob:",
    "media-src 'self' data: blob:",  # speech that was just made plays from memory
    "font-src 'self' data:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'none'",
    "frame-ancestors 'none'",
))

#: /frame.html shows HTML that a model or a plugin wrote. Its scripts run, but in a page without an address of its own:
#: no cookies, no storage, no way to read the app and no network.
FRAME = "; ".join((
    "sandbox allow-scripts",
    "default-src 'none'",
    "script-src 'unsafe-inline'",
    "style-src 'unsafe-inline'",
    "img-src data: blob:",
    "media-src data: blob:",
    "font-src data:",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'self'",
))

FRAME_PAGE = '/frame.html'


def headers(path: str) -> dict[str, str]:
    frame = path == FRAME_PAGE
    return {
        'Content-Security-Policy': FRAME if frame else APP,
        'X-Frame-Options': 'SAMEORIGIN' if frame else 'DENY',
        'X-Content-Type-Options': 'nosniff',
        'Referrer-Policy': 'same-origin',
    }


def protected(application):
    """The WSGI application with these headers on every answer. A stricter rule that a view set for itself stays."""
    def serve(environ, start_response):
        def start(status, sent, *rest):
            have = {name.lower() for name, _ in sent}
            extra = [(name, value) for name, value in headers(environ.get('PATH_INFO', '')).items() if name.lower() not in have]
            return start_response(status, [*sent, *extra], *rest)
        return application(environ, start)
    return serve


if __name__ == '__main__':  # `vite preview` and the browser tests send what the servers send
    import json
    print(json.dumps({'app': headers('/'), 'frame': headers(FRAME_PAGE)}))
