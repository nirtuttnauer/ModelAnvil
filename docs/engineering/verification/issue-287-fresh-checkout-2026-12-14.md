# Issue #287 — fresh-checkout setup verification

Date: 2026-12-14
Host: macOS 27.2.1, Apple Silicon (`arm64`)
Python: 3.12.15 (uv-managed)
Node.js: 24.24.0
Docker: not used

## Failure reproduced before the fix

The checkout documented `python3.12` as the setup interpreter, but the machine only had Python 3.9.6 on `PATH`. The active Node.js was 26.13.1 while the web workspace pins Node 24.x. `make setup` therefore failed before it could explain either requirement.

## Changes verified

- `make setup` now selects Python 3.12 from `PATH`, then an existing uv-managed installation, then falls back to the system interpreter so the check can report a useful error.
- `scripts/check_setup.py` rejects Python and Node major-version mismatches before installing dependencies.
- `.python-version` makes the Python requirement discoverable by uv/pyenv.
- Setup installs the pinned development tools as well as runtime requirements.
- `make run-api` and `make run-web` provide documented single-command development starts.

## Clean setup run

The implementation worktree had no `.venv` or `web/node_modules` before this run.

```sh
PATH=<node-24-bin>:$PATH make setup PYTHON3=<uv-python-3.12>
```

Result:

```text
Local runtime check passed: Python 3.12 and Node.js 24.
Successfully installed Django==5.2.18 ... ruff==0.17.6 pre-commit==4.7.0 tblib==3.2.2
Running migrations... OK
Created default tenant: Default Organization
Created default project: Primary Foundation Model
Created admin user: admin@modelanvil.local
System check identified no issues (0 silenced).
npm --prefix web ci
added 369 packages, and audited 370 packages in 10s
found 0 vulnerabilities
```

## First run smoke

Both processes were started from the repository root using only the documented targets:

```sh
make run-api
make run-web
```

Observed:

```text
GET http://127.0.0.1:8000/api/v1/health/ -> 200 {"status": "ok"}
GET http://127.0.0.1:5173/ -> 200 <!doctype html> ...
```

The runtime-check unit suite also passed: `python -m unittest tests.test_setup -v` (6 tests).
