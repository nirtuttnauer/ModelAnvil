"""ModelAnvil Django settings.

Single module, environment-driven. The control plane must run identically
across environments; the only things that change are the database backend,
secret material, and toggles. Tests run on an in-memory/temporary SQLite
database by default so the suite is dependency-free, and production uses
PostgreSQL via ``DATABASE_URL``-style env vars.
"""

from __future__ import annotations

import os
import json
import sys
from pathlib import Path

from modelanvil.core.installation_secrets import django_secret, load_secret_files, refuse_public_default

# Containers get these as files (NAME_FILE=/path) so that no secret sits in a Compose file.
load_secret_files(os.environ, ('DJANGO_SECRET_KEY', 'MODELANVIL_SECRETS_KEY', 'DATABASE_PASSWORD', 'MODELANVIL_S3_SECRET_KEY', 'RABBITMQ_URL'))

BASE_DIR = Path(__file__).resolve().parent.parent
# Writable state (SQLite database, media, artifacts, downloaded models). It defaults to the
# checkout; the desktop app points it at the per-user data folder because its bundled code is read-only.
MODELANVIL_HOME = Path(os.environ.get("MODELANVIL_HOME") or BASE_DIR)
# Set by modelanvil.desktop: a single-user install on the person's own computer.
MODELANVIL_DESKTOP = os.environ.get("MODELANVIL_DESKTOP") == "1"

# Operator-owned allowlist; entries bind installed code and secret references to tenants.
MODELANVIL_PLUGINS = json.loads(os.environ.get("MODELANVIL_PLUGINS") or "{}")

import tempfile
MODELANVIL_DEVICE_LOCK_ROOT = os.environ.get('MODELANVIL_DEVICE_LOCK_ROOT',
    str(Path(tempfile.gettempdir()) / f'modelanvil-devices-{os.getuid() if hasattr(os, "getuid") else "local"}'))

# Trusted local CPU conversion tools; paths and SHA-256 pins never come from HTTP.
MODELANVIL_CPU_EXPORT_TOOLS = json.loads(os.environ.get("MODELANVIL_CPU_EXPORT_TOOLS") or "{}")
# Folders knowledge bases may sync from, as JSON {"name": "/absolute/path"}. Empty disables folder sync.
MODELANVIL_KNOWLEDGE_FOLDER_ROOTS = json.loads(os.environ.get('MODELANVIL_KNOWLEDGE_FOLDER_ROOTS') or '{}')
# TASK-41 inference-only llama.cpp Vulkan server (MoltenVK on the qualified Apple GPU) and the
# operator's explicit CPU fallback opt-in; never supplied over HTTP.
MODELANVIL_VULKAN_INFERENCE = json.loads(os.environ.get("MODELANVIL_VULKAN_INFERENCE") or "{}")
# Experimental: fine-tuned (Safetensors) chat models stay loaded between replies too. An idle model keeps its memory
# until the keep-alive below runs out, another model is used, or the process stops.
MODELANVIL_EXPERIMENTAL_KEEP_CHAT_LOADED = os.environ.get('MODELANVIL_EXPERIMENTAL_KEEP_CHAT_LOADED') == '1'
# How long an idle chat model stays loaded (seconds); 0 unloads after every request.
MODELANVIL_INFERENCE_KEEP_ALIVE_SECONDS = int(os.environ.get('MODELANVIL_INFERENCE_KEEP_ALIVE_SECONDS') or 300)
# Separate from acquisition tokens: exact tenant/project/repository publication grants.
MODELANVIL_HUB_EXPORT_TARGETS = json.loads(os.environ.get("MODELANVIL_HUB_EXPORT_TARGETS") or "{}")
# In-app publishing with a project's connected Hugging Face account creates private repositories unless
# the installation owner allows public ones. Extra HTTPS storage origins for LFS uploads may be installed here.
MODELANVIL_HUB_PUBLISH_PUBLIC = os.environ.get('MODELANVIL_HUB_PUBLISH_PUBLIC', '').lower() in ('1', 'true', 'yes')
MODELANVIL_HUB_PUBLISH_ORIGINS = [o for o in os.environ.get('MODELANVIL_HUB_PUBLISH_ORIGINS', '').split(',') if o.startswith('https://')]

# Operator secrets are keyed by tenant UUID:project UUID; ambient Hub credentials are ignored.
MODELANVIL_HUB_TOKENS = json.loads(os.environ.get('MODELANVIL_HUB_TOKENS', '{}'))
# Files of one Hub model download fetched at the same time (1 = one after another).
MODELANVIL_MODEL_IMPORT_PARALLEL = max(1, min(8, int(os.environ.get('MODELANVIL_MODEL_IMPORT_PARALLEL', '4'))))
MODELANVIL_MCP_SERVERS = json.loads(os.environ.get('MODELANVIL_MCP_SERVERS', '{}'))
MODELANVIL_MCP_SERVER_KEYS = json.loads(os.environ.get('MODELANVIL_MCP_SERVER_KEYS', '{}'))
if not isinstance(MODELANVIL_MCP_SERVERS, dict) or not isinstance(MODELANVIL_MCP_SERVER_KEYS, dict):
    raise ValueError('MCP configuration must map tenant:project identifiers to installed targets and host credentials.')
MODELANVIL_EXTERNAL_PROVIDERS = json.loads(os.environ.get('MODELANVIL_EXTERNAL_PROVIDERS', '{}'))
MODELANVIL_EXTERNAL_PROVIDER_KEYS = json.loads(os.environ.get('MODELANVIL_EXTERNAL_PROVIDER_KEYS', '{}'))
if not isinstance(MODELANVIL_EXTERNAL_PROVIDERS, dict) or not isinstance(MODELANVIL_EXTERNAL_PROVIDER_KEYS, dict):
    raise ValueError('MODELANVIL_EXTERNAL_PROVIDERS must map tenant:project identifiers to installed targets.')
# Offer the open models of the OpenCode program installed here (1 or 0). Everyone who can use this server would use its
# owner's OpenCode account, so only the desktop app does it without being asked.
MODELANVIL_OPENCODE = os.environ.get('MODELANVIL_OPENCODE', '1' if MODELANVIL_DESKTOP else '0') == '1'
# Whether a project administrator may save their own OpenCode API key. production.py turns it off unless the operator allows it.
MODELANVIL_OPENCODE_KEYS = os.environ.get('MODELANVIL_OPENCODE_KEYS', '1') == '1'
if not isinstance(MODELANVIL_HUB_TOKENS, dict) or any(not isinstance(v, str) or not v for v in MODELANVIL_HUB_TOKENS.values()):
    raise ValueError('MODELANVIL_HUB_TOKENS must map tenant:project identifiers to nonempty tokens.')

# ---------------------------------------------------------------------------
# Secrets & environment
# ---------------------------------------------------------------------------
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"
# A local installation without DJANGO_SECRET_KEY makes its own in <MODELANVIL_HOME>/secret-key on first start.
# Values published in this repository are refused in every mode.
SECRET_KEY = django_secret(os.environ, home=MODELANVIL_HOME, debug=DEBUG, command=sys.argv[1] if len(sys.argv) > 1 else "")
MODELANVIL_SELF_SERVICE_ACCOUNTS = os.environ.get("MODELANVIL_SELF_SERVICE_ACCOUNTS", "1" if DEBUG else "0") == "1"
MODELANVIL_SEND_RESET_EMAIL = os.environ.get("MODELANVIL_SEND_RESET_EMAIL", "").lower() in {"1", "true", "yes"}
MODELANVIL_SEND_INVITE_EMAIL = os.environ.get("MODELANVIL_SEND_INVITE_EMAIL", "").lower() in {"1", "true", "yes"}
# Members plus pending invitations allowed in one workspace. 0 means no limit.
MODELANVIL_WORKSPACE_MEMBER_LIMIT = int(os.environ.get("MODELANVIL_WORKSPACE_MEMBER_LIMIT", "50") or 0)
# Without email delivery, a debug server can return the reset code in the API
# response. Anyone who can reach the server could then reset any account, so it
# stays off unless a developer opts in on a machine only they can reach.
MODELANVIL_SHOW_RESET_CODE = DEBUG and os.environ.get("MODELANVIL_SHOW_RESET_CODE", "").lower() in {"1", "true", "yes"}
MODELANVIL_LOCAL_MODEL_DIR = os.environ.get("MODELANVIL_LOCAL_MODEL_DIR", "")
ALLOWED_HOSTS = [
    h.strip()
    for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1,testserver").split(",")
    if h.strip()
]

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
# Default: SQLite (dev + tests). Set DATABASE_ENGINE=postgresql for a real
# Postgres via DATABASE_NAME/USER/PASSWORD/HOST/PORT.
_db_engine = os.environ.get("DATABASE_ENGINE", "sqlite")
if _db_engine == "postgresql":
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.environ.get("DATABASE_NAME", "modelanvil"),
            "USER": os.environ.get("DATABASE_USER", "modelanvil"),
            "PASSWORD": os.environ.get("DATABASE_PASSWORD", ""),
            "HOST": os.environ.get("DATABASE_HOST", "localhost"),
            "PORT": os.environ.get("DATABASE_PORT", "5432"),
        }
    }
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": MODELANVIL_HOME / os.environ.get("DATABASE_NAME", "modelanvil.db"),
            # Acquire the writer lock before reads so worker heartbeats cannot
            # invalidate a later lock upgrade in a local API write transaction.
            "OPTIONS": {"transaction_mode": "IMMEDIATE", "timeout": 30},
            # HTTP tests need separate connections instead of shared in-memory SQLite.
            "TEST": {"NAME": os.environ.get("DATABASE_TEST_NAME")},
        }
    }

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
# pg-tagged tests run only in the Postgres CI job. On SQLite they are not
# selected; `--tag=pg` still runs them and fails if Postgres is down.
TEST_RUNNER = "modelanvil.core.test_runner.Runner"

# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------
INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    # third-party
    "rest_framework",
    "django_filters",
    "corsheaders",
    # modelanvil apps (order matters for signal wiring)
    "modelanvil.core",
    "modelanvil.identity",
    "modelanvil.jobs",
    "modelanvil.compute",
    "modelanvil.artifacts",
    "modelanvil.data",
    "modelanvil.runners",
    "modelanvil.plugins",
    "modelanvil.budgets",
    "modelanvil.builds",
    "modelanvil.annotation",
    "modelanvil.rag",
    "modelanvil.context_lab",
    "modelanvil.releases",
    "modelanvil.ops",
    "modelanvil.acceptance",
    "modelanvil.agent_access",
    "modelanvil.live",
    "modelanvil.api",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    # request id + structured error envelope
    "modelanvil.core.middleware.RequestIdMiddleware",
    # request timing for the Logs view and the optional Prometheus endpoint;
    # it wraps ExceptionMiddleware so it also times requests that fail.
    "modelanvil.ops.middleware.RequestTelemetryMiddleware",
    # tells teammates' open screens about each successful write (live channel)
    "modelanvil.live.changes.LiveChangeMiddleware",
    "modelanvil.core.middleware.ExceptionMiddleware",
]

# Live teamwork channel: presence, cursors and change events between teammates'
# browsers, served by `manage.py live_server` at /api/v1/live/socket/. The
# single-user desktop app turns it off.
MODELANVIL_LIVE_ENABLED = os.environ.get("MODELANVIL_LIVE", "1").lower() not in {"0", "false", "no", "off"}

# Prometheus scraping is off unless an operator sets a bearer token. The
# endpoint is /metrics; send "Authorization: Bearer <token>".
MODELANVIL_PROMETHEUS_TOKEN = os.environ.get("MODELANVIL_PROMETHEUS_TOKEN", "")

ROOT_URLCONF = "modelanvil.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "web" / "dist"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "modelanvil.wsgi.application"

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
AUTH_USER_MODEL = "identity.User"

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

# ---------------------------------------------------------------------------
# DRF
# ---------------------------------------------------------------------------
REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [
        "modelanvil.identity.auth.ApiKeyAuthentication",
        "rest_framework.authentication.SessionAuthentication",
    ],
    "DEFAULT_PERMISSION_CLASSES": [
        "rest_framework.permissions.IsAuthenticated",
    ],
    "DEFAULT_FILTER_BACKENDS": [
        "django_filters.rest_framework.DjangoFilterBackend",
        "rest_framework.filters.SearchFilter",
        "rest_framework.filters.OrderingFilter",
    ],
    "DEFAULT_PAGINATION_CLASS": "modelanvil.core.pagination.CursorPagination",
    "PAGE_SIZE": 50,
    "EXCEPTION_HANDLER": "modelanvil.core.exceptions.api_exception_handler",
    "DEFAULT_RENDERER_CLASSES": [
        "rest_framework.renderers.JSONRenderer",
    ],
    "DEFAULT_THROTTLE_RATES": {
        # Overridable so the end-to-end suite (scripts/e2e_server.py) can create many accounts quickly.
        "anon": os.environ.get("MODELANVIL_ANON_THROTTLE", "60/min"),
        "accounts": os.environ.get("MODELANVIL_ACCOUNTS_THROTTLE", "10/min"),
        "activation": "60/min",
        "agent_registration": "30/hour",
        "user": "600/min",
        "worker": "1200/min",
    },
}

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
CORS_ALLOW_ALL_ORIGINS = DEBUG
from corsheaders.defaults import default_headers
CORS_ALLOW_HEADERS = (*default_headers, 'x-project-id', 'idempotency-key', 'mcp-protocol-version', 'mcp-method', 'mcp-name')
CORS_EXPOSE_HEADERS = ['X-Request-Id', 'Idempotency-Retention', 'Idempotency-Replayed', 'WWW-Authenticate']
CORS_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if o.strip()
]

# ---------------------------------------------------------------------------
# i18n / static / media
# ---------------------------------------------------------------------------
LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"

# Private workloads never use external judges, generation, analytics or support upload.
MODELANVIL_OFFLINE = os.environ.get('MODELANVIL_OFFLINE', '0') == '1'
# Ask the release feed whether a newer ModelAnvil is out (About panel, check_updates).
MODELANVIL_UPDATE_CHECK = os.environ.get('MODELANVIL_UPDATE_CHECK', '1') != '0'
MODELANVIL_UPDATE_FEED = os.environ.get('MODELANVIL_UPDATE_FEED', '')
MODELANVIL_PUBLIC_MODEL_DOWNLOADS = os.environ.get('MODELANVIL_PUBLIC_MODEL_DOWNLOADS', '0') == '1'
# Experimental: fine-tuning a small model with a bigger teacher (docs/engineering/distillation.md). Off by default.
MODELANVIL_EXPERIMENTAL_DISTILLATION = os.environ.get('MODELANVIL_EXPERIMENTAL_DISTILLATION', '0') == '1'
# Experimental: group-relative RL with checked answers on the real pinned SmolLM2 (CPU worker). Off by default.
MODELANVIL_EXPERIMENTAL_CHECKED_RL = os.environ.get('MODELANVIL_EXPERIMENTAL_CHECKED_RL', '0') == '1'
# Experimental: train any imported Hugging Face causal LM (0.5B-8B+) with mixed precision, LoRA/QLoRA, packing,
# gradient checkpointing and multi-GPU (docs/engineering/scale-training.md). Off by default.
MODELANVIL_EXPERIMENTAL_SCALE_TRAINING = os.environ.get('MODELANVIL_EXPERIMENTAL_SCALE_TRAINING', '0') == '1'
# Experimental: deployments that retrain themselves on failure-inbox fixes and promote only on a passed gate
# (docs/engineering/deployments.md, manage.py improve_deployments). Off by default.
MODELANVIL_EXPERIMENTAL_SELF_TRAINING = os.environ.get('MODELANVIL_EXPERIMENTAL_SELF_TRAINING', '0') == '1'
# Experimental: canary rollouts that send a share of a deployment's traffic to a new version and promote or roll back
# on what it served (docs/engineering/deployments.md, manage.py watch_canaries). Off by default.
MODELANVIL_EXPERIMENTAL_CANARY = os.environ.get('MODELANVIL_EXPERIMENTAL_CANARY', '0') == '1'
# Experimental: model memory, a per-deployment record of what each live version learned and why it went live
# (docs/engineering/deployments.md). Off by default.
MODELANVIL_EXPERIMENTAL_MODEL_MEMORY = os.environ.get('MODELANVIL_EXPERIMENTAL_MODEL_MEMORY', '0') == '1'
# Experimental: head-to-head benchmark of a small trained specialist against a large prompted model
# (python -m modelanvil.head_to_head, docs/engineering/head-to-head-benchmark.md). Off by default; the CLI reads the env var.
MODELANVIL_EXPERIMENTAL_HEAD_TO_HEAD = os.environ.get('MODELANVIL_EXPERIMENTAL_HEAD_TO_HEAD', '0') == '1'
# Kubernetes and Slurm compute connectors (experimental, off by default).
MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS = os.environ.get('MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS', '0') == '1'
# Model passports are signed with Ed25519. Base64 of a 32-byte seed; when unset the key is derived from SECRET_KEY.
MODELANVIL_PASSPORT_SIGNING_KEY = os.environ.get('MODELANVIL_PASSPORT_SIGNING_KEY', '')
# Remote checkpoint pointers use a separate signing domain. Base64 of a 32-byte seed;
# when unset the key is domain-separated from SECRET_KEY so passport keys are not reused.
MODELANVIL_CHECKPOINT_SIGNING_KEY = os.environ.get('MODELANVIL_CHECKPOINT_SIGNING_KEY', '')
# Experimental: projects in one organization share trained models with each other (docs/engineering/model-passport.md). Off by default.
MODELANVIL_EXPERIMENTAL_EXCHANGE = os.environ.get('MODELANVIL_EXPERIMENTAL_EXCHANGE', '0') == '1'
# Experimental, needs the exchange too: publish a shared model's passport to anyone who can reach this server,
# with its scores re-run by ModelAnvil before they count as checked. Off by default.
MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS = os.environ.get('MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS', '0') == '1'
# Train on another computer at home: helper mode and paired computers on the local network
# (docs/engineering/home-training.md). Experimental, off by default.
MODELANVIL_EXPERIMENTAL_HOME_TRAINING = os.environ.get('MODELANVIL_EXPERIMENTAL_HOME_TRAINING', '0') == '1'
# A phone on the home network runs evaluation cases in its browser while it charges.
MODELANVIL_EXPERIMENTAL_PHONE_HELPER = os.environ.get('MODELANVIL_EXPERIMENTAL_PHONE_HELPER', '0') == '1'
# Largest model snapshot this install imports and stages. Bigger models (8B in bf16 is ~16 GB) need a higher limit.
MODELANVIL_MODEL_MAX_GIB = int(os.environ.get('MODELANVIL_MODEL_MAX_GIB', '40' if MODELANVIL_EXPERIMENTAL_SCALE_TRAINING else '8'))
MODELANVIL_ACQUISITION_ORIGINS = [v.strip() for v in os.environ.get('MODELANVIL_ACQUISITION_ORIGINS',
    'https://huggingface.co,https://us.aws.cdn.hf.co,https://us.gcp.cdn.hf.co,https://cdn-lfs.huggingface.co,https://cdn-lfs-us-1.hf.co,https://cas-bridge.xethub.hf.co,https://cdn-lfs.hf.co,https://api.github.com,https://raw.githubusercontent.com,https://github.com,https://archive.ics.uci.edu').split(',') if v.strip()]
# Optional research web search, off by default. JSON such as {"provider": "searxng", "endpoint": "https://search.example"}
# or {"provider": "brave", "api_key": "..."}. Projects must also approve the provider origin in Privacy settings.
# Agent access (MCP server + OAuth). Set MODELANVIL_PUBLIC_URL when ModelAnvil runs behind a proxy so the
# issuer and MCP resource URLs match what agents see. Extra browser origins may call /mcp when listed here.
MODELANVIL_PUBLIC_URL = os.environ.get('MODELANVIL_PUBLIC_URL', '').rstrip('/')
MODELANVIL_MCP_ALLOWED_ORIGINS = [v.strip() for v in os.environ.get('MODELANVIL_MCP_ALLOWED_ORIGINS', '').split(',') if v.strip()]
# Remote MCP servers people connect from Settings. Credentials are sealed with a key derived from
# MODELANVIL_SECRETS_KEY (falls back to SECRET_KEY). MODELANVIL_MCP_CONNECT_ORIGINS, when set, is the only
# list of origins that may be connected; private addresses need MODELANVIL_MCP_ALLOW_PRIVATE.
MODELANVIL_SECRETS_KEY = refuse_public_default('MODELANVIL_SECRETS_KEY', os.environ.get('MODELANVIL_SECRETS_KEY', ''))
MODELANVIL_MCP_CONNECT_ORIGINS = [v.strip().rstrip('/') for v in os.environ.get('MODELANVIL_MCP_CONNECT_ORIGINS', '').split(',') if v.strip()]
MODELANVIL_MCP_ALLOW_PRIVATE = os.environ.get('MODELANVIL_MCP_ALLOW_PRIVATE', '').lower() in ('1', 'true', 'yes')
MODELANVIL_WEB_SEARCH = json.loads(os.environ.get('MODELANVIL_WEB_SEARCH') or '{}')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['DO_NOT_TRACK'] = '1'
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"

MEDIA_URL = "media/"
MEDIA_ROOT = MODELANVIL_HOME / "media"

# ---------------------------------------------------------------------------
# ModelAnvil platform settings
# ---------------------------------------------------------------------------
# Where immutable artifacts live. In production this is object storage; the
# filesystem backend is the dev/test default.
# Live host CPU/memory/disk/GPU readings for engineers. Turn off (0) on a host
# shared by several organizations, where host load is not one tenant's data.
MODELANVIL_SYSTEM_MONITOR = os.environ.get("MODELANVIL_SYSTEM_MONITOR", "1") != "0"

MODELANVIL = {
    "artifact_backend": os.environ.get("MODELANVIL_ARTIFACT_BACKEND", "filesystem"),
    "artifact_root": os.environ.get(
        "MODELANVIL_ARTIFACT_ROOT", str(MODELANVIL_HOME / "storage" / "artifacts")
    ),
    "s3_endpoint_url": os.environ.get("MODELANVIL_S3_ENDPOINT", ""),
    "s3_bucket": os.environ.get("MODELANVIL_S3_BUCKET", ""),
    "s3_region": os.environ.get("MODELANVIL_S3_REGION", "us-east-1"),
    "s3_access_key": os.environ.get("MODELANVIL_S3_ACCESS_KEY", ""),
    "s3_secret_key": os.environ.get("MODELANVIL_S3_SECRET_KEY", ""),
    # Lease / fencing defaults for the execution protocol.
    "worker_lease_seconds": int(os.environ.get("MODELANVIL_WORKER_LEASE_SECONDS", "300")),
    "worker_heartbeat_grace_seconds": int(
        os.environ.get("MODELANVIL_WORKER_HEARTBEAT_GRACE_SECONDS", "900")
    ),
    "worker_credential_seconds": int(
        os.environ.get("MODELANVIL_WORKER_CREDENTIAL_SECONDS", str(30 * 24 * 60 * 60))
    ),
    "max_attempts_default": int(os.environ.get("MODELANVIL_MAX_ATTEMPTS", "3")),
    # Outbox flush batch size.
    "outbox_batch_size": int(os.environ.get("MODELANVIL_OUTBOX_BATCH", "100")),
}

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {"()": "modelanvil.core.logging.JsonFormatter"},
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "json",
        },
        # Recent records for the in-app Logs view (raw text stays out).
        "buffer": {"class": "modelanvil.ops.telemetry.BufferHandler"},
        # Structured events (job, run and inference changes) on stdout.
        "events_console": {
            "class": "logging.StreamHandler",
            "formatter": "json",
            "level": os.environ.get("MODELANVIL_EVENT_STDOUT_LEVEL", "INFO"),
        },
    },
    "root": {
        "handlers": ["console", "buffer"],
        "level": os.environ.get("LOG_LEVEL", "INFO"),
    },
    "loggers": {
        **{name: {"handlers": ["console", "buffer"], "level": "INFO", "propagate": False}
           for name in ('django.server', 'django.request')},
        "modelanvil.events": {"handlers": ["buffer", "events_console"], "level": "INFO", "propagate": False},
        # Request timing stays in the Logs view; django.request already logs 4xx/5xx to stdout.
        "modelanvil.events.http": {"handlers": ["buffer"], "level": "INFO", "propagate": False},
    },
}

# Keep SQLite coverage while explicit --tag=pg runs fail if Postgres is missing.
TEST_RUNNER = "modelanvil.core.test_runner.Runner"
