# Contributing to ModelAnvil

Bug reports and pull requests are welcome. For a bug report, include reproduction steps, expected behavior, and your Python/Node versions. Remove credentials, private datasets, and identifying logs before sharing them.

Follow the [local setup](README.md#local-development), then install the developer tools and the pre-commit hooks once:

```sh
.venv/bin/pip install -r requirements.dev.txt
.venv/bin/pre-commit install
```

Before opening a pull request, run:

```sh
make lint check test migration-check smoke
cd web
npm ci
npm test
npm run build
npm run build-storybook
```

Keep changes focused. Add a regression test for substantive behavior changes and update API contracts when request or response fields change. Use Storybook's synthetic fixtures for UI examples.

`make test` runs one test process per CPU core. Set `TEST_PARALLEL=1` for a serial run, which is easier to debug with `pdb`. To run one module, pass its label, for example `.venv/bin/python manage.py test modelanvil.api.test_local_serving`. The web app needs Node 24 (`nvm use` reads `.nvmrc`); `npm ci` refuses older Node.

CI uses a file-backed SQLite test database so HTTP server threads have separate connections. To use the same setup locally, set `DATABASE_TEST_NAME` to an unused temporary file path before `make test`.

Preserve tenant/project isolation, permission checks, artifact integrity, cancellation and usage accounting. Distinguish measured execution from demo fixtures and hardware/production qualification. Do not commit local databases, model weights, dataset contents, credentials or generated verification output.

Contributions are licensed under the repository's [MIT license](LICENSE). Dataset and model licenses remain separate from the software license.
