# Contributing to ModelAnvil

Bug reports and pull requests are welcome. For a bug report, include reproduction steps, expected behavior, and your Python/Node versions. Remove credentials, private datasets, and identifying logs before sharing them.

Follow the [local setup](README.md#local-development) (`make setup` with Python 3.12 and Node.js 24), then install the developer tools and the pre-commit hooks once:

```sh
.venv/bin/pip install -r requirements.dev.txt
.venv/bin/pre-commit install
```

Before opening a pull request, run:

```sh
make lint check test migration-check smoke
make test-e2e   # browser journeys, see docs/engineering/e2e-tests.md
cd web
npm test
npm run build
npm run build-storybook
```

`make premerge` runs the backend suite, the web tests and builds, and the PostgreSQL-tagged tests on the CI Docker images in one command. It needs Docker.

If you add or change an API route, run `.venv/bin/python scripts/api_routes.py` to refresh the route index in [docs/api.md](docs/api.md), and describe the route in the OpenAPI document. If you change the capability table in the README, run `python scripts/capability_labels.py --check-readme`.

Keep changes focused. Add a regression test for substantive behavior changes and update API contracts when request or response fields change. Use Storybook's synthetic fixtures for UI examples.

`make test` runs one test process per CPU core. Set `TEST_PARALLEL=1` for a serial run, which is easier to debug with `pdb`. To run one module, pass its label, for example `.venv/bin/python manage.py test modelanvil.api.test_local_serving`. The web app needs Node 24 (`nvm use` reads `.nvmrc`); `npm ci` refuses older Node.

CI uses a file-backed SQLite test database so HTTP server threads have separate connections. To use the same setup locally, set `DATABASE_TEST_NAME` to an unused temporary file path before `make test`.

Preserve tenant/project isolation, permission checks, artifact integrity, cancellation and usage accounting. Distinguish measured execution from demo fixtures and hardware/production qualification. Do not commit local databases, model weights, dataset contents, credentials or generated verification output.

Contributions are licensed under the repository's [Apache License 2.0](LICENSE), as described in section 5 of the license. Dataset and model licenses remain separate from the software license.
