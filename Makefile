PYTHON ?= .venv/bin/python
# Test processes for `make test`. `auto` uses one per CPU core; set 1 for a serial run.
TEST_PARALLEL ?= auto
# Prefer an explicit Python 3.12 on PATH, then one already installed through uv,
# then the system interpreter so the setup check can explain a mismatch clearly.
PYTHON3 ?= $(shell command -v python3.12 2>/dev/null || (command -v uv >/dev/null 2>&1 && uv python find 3.12 2>/dev/null) || command -v python3)
NODE ?= node
NPM ?= npm

# First-time local setup: runtime checks, Python venv, migrations, dev workspace, web packages.
.PHONY: setup doctor run-api run-web
setup: doctor
	test -x $(PYTHON) || "$(PYTHON3)" -m venv .venv
	"$(PYTHON)" scripts/check_setup.py --python "$(PYTHON)" --node "$(NODE)"
	$(PYTHON) -m pip install -r requirements.txt -r requirements.dev.txt
	$(MAKE) migrate
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py bootstrap_dev
	$(MAKE) check
	$(NPM) --prefix web ci

doctor:
	"$(PYTHON3)" scripts/check_setup.py --python "$(PYTHON3)" --node "$(NODE)"

run-api:
	$(PYTHON) manage.py runserver 127.0.0.1:8000

run-web:
	$(NPM) --prefix web run dev -- --host 127.0.0.1

# Rebuild the GGUF engine (xllamacpp) from source for this machine's CPU. The PyPI wheel is
# portable (AVX2 only on x86), which leaves AVX-512/AMX unused: about 2x slower decode on such
# CPUs. Needs cmake and a C++ compiler; takes ~10 minutes. TLS is off: the engine only serves loopback.
.PHONY: engine-native
engine-native:
	version=$$(grep -E '^xllamacpp==' requirements.inference.txt | cut -d= -f3); \
	CMAKE_ARGS="$${CMAKE_ARGS:-} -DLLAMA_BUILD_BORINGSSL=OFF -DLLAMA_OPENSSL=OFF" \
	$(PYTHON) -m pip install --force-reinstall --no-deps --no-binary xllamacpp "xllamacpp==$$version"
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py engine_check

.PHONY: test-production
test-production:
	$(PYTHON) scripts/production_integration.py

.PHONY: lint check test test-pg isolated-eval premerge test-broker-integration test-accounting-integration test-worker-integration test-dataset-integration test-web test-cli test-e2e migrate migration-check smoke reconcile reconcile-compute prune-transfer-parts web-install web-build up down logs local
lint:
	$(PYTHON) -m ruff check .

check:
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py check

test:
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) -m django test -v 1 --parallel $(TEST_PARALLEL) --exclude-tag=pg

test-cli:
	$(PYTHON) -m unittest discover -s cli/tests
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) -m django test modelanvil.agent_access.test_cli_end_to_end

test-pg:
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) -m django test -v 1 --tag=pg

# Prefetch, then golden path and eval on a compose network with no egress.
isolated-eval:
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) scripts/isolated_eval.py

# Backend (Python 3.12), frontend test/build/storybook (Node 24), and the
# --tag=pg suite on the CI pgvector and RabbitMQ images. Writes an ANVIL-002 record.
premerge:
	$(PYTHON) scripts/premerge.py

test-broker-integration:
	@set -eu; \
	project=modelanvil-broker-test; \
	trap 'docker compose -p "$$project" -f compose.yaml down -v --remove-orphans' EXIT; \
	docker compose -p "$$project" -f compose.yaml up -d --wait db rabbitmq; \
	docker compose -p "$$project" -f compose.yaml run --build --rm --no-deps -e DJANGO_SETTINGS_MODULE=modelanvil.settings -e PYTHONPATH=/app -e LOG_LEVEL=WARNING api python -m django test modelanvil.jobs.test_broker -v 2

migrate:
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py migrate
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py replace_example_secret

test-accounting-integration:
	@set -eu; \
	project=modelanvil-accounting-test; \
	trap 'docker compose -p "$$project" -f compose.yaml down -v --remove-orphans' EXIT; \
	docker compose -p "$$project" -f compose.yaml up -d --wait db; \
	docker compose -p "$$project" -f compose.yaml run --build --rm --no-deps -e DJANGO_SETTINGS_MODULE=modelanvil.settings -e PYTHONPATH=/app -e LOG_LEVEL=WARNING api python -m django test modelanvil.budgets modelanvil.api.test_accounting -v 2

test-worker-integration:
	@set -eu; \
	project=modelanvil-worker-test; \
	trap 'docker compose -p "$$project" -f compose.yaml down -v --remove-orphans' EXIT; \
	docker compose -p "$$project" -f compose.yaml up -d --wait db; \
	docker compose -p "$$project" -f compose.yaml run --build --rm --no-deps -e DJANGO_SETTINGS_MODULE=modelanvil.settings -e PYTHONPATH=/app -e LOG_LEVEL=WARNING api python -m django test modelanvil.jobs.test_remote_worker modelanvil.jobs.test_remote_artifacts modelanvil.api.test_worker_egress modelanvil.api.test_worker_artifacts modelanvil.api.test_worker_artifact_http -v 2

migration-check:
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py makemigrations --check --dry-run

test-dataset-integration:
	@set -eu; \
	project=modelanvil-dataset-test; \
	trap 'docker compose -p "$$project" -f compose.yaml -f compose.dataset-tests.yaml down -v --remove-orphans' EXIT; \
	docker compose -p "$$project" -f compose.yaml -f compose.dataset-tests.yaml up -d --wait db; \
	docker compose -p "$$project" -f compose.yaml -f compose.dataset-tests.yaml run --build --rm --no-deps -e DJANGO_SETTINGS_MODULE=modelanvil.settings -e PYTHONPATH=/app api python -m django test modelanvil.data.test_preparation modelanvil.api.test_dataset_preparation modelanvil.api.test_dataset_preparation_http -v 1

test-web:
	cd web && npm test

.PHONY: test-web-browser
test-web-browser:
	cd web && npm run test:browser

smoke:
	PYTHONPATH=. $(PYTHON) -m scripts.smoke

reconcile:
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py reconcile_leases

reconcile-compute:
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py reconcile_compute

prune-transfer-parts:
	@test -n "$(RETENTION_DAYS)" || { echo "Set RETENTION_DAYS to an approved retention period."; exit 2; }
	DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $(PYTHON) manage.py prune_transfer_parts --retention-days "$(RETENTION_DAYS)"

web-install:
	cd web && npm ci

web-build:
	cd web && npm ci && npm run build

up:
	docker compose -f compose.yaml up --build

down:
	docker compose -f compose.yaml down

logs:
	docker compose -f compose.yaml logs -f api db rabbitmq object-store outbox-publisher lease-reconciler web

# Installation owner entry point; user training runs are launched in the browser.
local:
	.venv-gpu/bin/python manage.py run_local

# Browser journeys against a throwaway API and the built web app (needs web/node_modules).
test-e2e:
	cd web && E2E_PYTHON=$(abspath $(PYTHON)) npx playwright test
