"""Bounded HTTP workers; training runs in a separate process."""
import os

bind = '0.0.0.0:8000'
# Each worker answers several requests at once, so a long chat answer, a download or a large file check never holds up the
# rest of the app. A worker that answers one at a time is also stopped after `timeout` seconds in the middle of an answer.
worker_class = 'gthread'
workers = int(os.environ.get('GUNICORN_WORKERS', '2'))
threads = int(os.environ.get('GUNICORN_THREADS', '8'))
# A worker with no free thread leaves the next request to the other one instead of queueing it behind long answers.
worker_connections = threads
keepalive = 0  # One request per connection: an idle connection from the proxy must not take one of those places.
timeout = 60  # A worker that stops responding altogether; not a limit on one request.
graceful_timeout = 30
preload_app = True
accesslog = None  # Avoid retaining sensitive query strings and artifact grant IDs.
errorlog = '-'
forwarded_allow_ips = '*'
control_socket_disable = True
