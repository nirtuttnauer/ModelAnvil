# Contributing to ModelAnvil

Reports and pull requests are welcome. [Pick a form](https://github.com/nirtuttnauer/ModelAnvil/issues/new/choose): something broke, something was confusing, or how your build went. Remove credentials, private data and identifying logs before you share them. Everyone here follows the [code of conduct](CODE_OF_CONDUCT.md).

## What happens to your report

One person looks after ModelAnvil. You get a first answer within seven days.

Once a week, in about 30 minutes, the maintainer:

1. Reads every new issue and gives it one label: `bug` (something broke), `confusing` (it works, but people get stuck), `build result` (how a trained model did), `question`, or `enhancement` (an idea).
2. Answers each one, oldest first, and says the next step: a fix, a question back, a place on the list, or a kind no.
3. Closes what is done, and moves anything that stops people from finishing a build to the top.

Afterwards every open issue has a label and a next step.

Found a security problem? Do not open a public issue. [Report it privately](SECURITY.md); that page also says when you get an answer.

## Development setup

Follow the [local setup](docs/engineering/developer-guide.md#local-development) (`make setup` with Python 3.12 and Node.js 24), then install the developer tools and the pre-commit hooks once:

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

If you add or change an API route, run `.venv/bin/python scripts/api_routes.py` to refresh the route index in [docs/api.md](docs/api.md), and describe the route in the OpenAPI document. If you change the [capability table](docs/engineering/capability-table.md), run `python scripts/capability_labels.py --check-readme`.

## Pull requests

`main` is protected: every change lands through a pull request with one approving review and green required checks. Merges use merge commits.

These checks block a merge. The list matches the `protect-main` ruleset in the repository settings; change both together.

| Required check | What it protects |
| --- | --- |
| `lint` | Undefined names, unused code and likely bugs, by the rules in `ruff.toml` |
| `backend` | The server tests, migrations, a fresh local setup and the `anvil` CLI |
| `frontend` | The web tests, the web build and Storybook |
| `production` | The production images start and answer over HTTPS |
| `pgvector` | The tests that need PostgreSQL and RabbitMQ, and the retrieval report |
| `golden-path` | Installing, training a small model and loading the result |

These run too, but do not block a merge by themselves. Look at a red one before you merge.

- `browser` (the E2E workflow) runs the browser journeys and compares screenshots.
- `deploy-validation` checks the Helm chart, the Compose profiles and the installer.
- `desktop-macos`, `desktop-windows` and `desktop-linux` build the installers. On a pull request they run only when desktop, packaging or dependency files change; on `main` they always run, and the release workflow builds them again.
- `docker` builds the server images. A pull request builds only the images its files end up in; `main` builds and publishes all four. It does not wait for the desktop builds.

[`scripts/ci_changes.py`](scripts/ci_changes.py) holds the list of files that trigger the slow builds.

Sometimes GitHub has no free machine and cancels a job before its first step. The Retry machine shortages workflow runs such a job again, twice at most, and puts a **Build machines** status on the commit. It never re-runs a failed test. If the status says there was still no machine, no check found a problem with your change.

- Keep changes focused. Use a title that says what changes for the person using ModelAnvil, such as "Stop fine-tuning early when validation stops improving".
- Add a line to the `## [Unreleased]` section of [CHANGELOG.md](CHANGELOG.md) for anything a user, operator or API client would notice, under Added, Changed, Deprecated, Removed, Fixed or Security, with the pull request number. Internal refactors, tests and CI changes don't need one.
- UI changes: include before and after screenshots, light and dark, desktop and phone where the layout changes. If the change moves a visual baseline, refresh it as described in [docs/engineering/e2e-tests.md](docs/engineering/e2e-tests.md).
- Public wording (the README, release notes, the GitHub page and text in the app) must match the [claims page](docs/product/claims.md). Change the sentence there first, with its proof.
- Experimental features stay off by default behind a flag until they are measured.

Add a regression test for substantive behavior changes and update API contracts when request or response fields change. Use Storybook's synthetic fixtures for UI examples.

`make test` runs one test process per CPU core. Set `TEST_PARALLEL=1` for a serial run, which is easier to debug with `pdb`. To run one module, pass its label, for example `.venv/bin/python manage.py test modelanvil.api.test_local_serving`. The web app needs Node 24 (`nvm use` reads `.nvmrc`); `npm ci` refuses older Node.

CI uses a file-backed SQLite test database so HTTP server threads have separate connections. To use the same setup locally, set `DATABASE_TEST_NAME` to an unused temporary file path before `make test`.

Preserve tenant/project isolation, permission checks, artifact integrity, cancellation and usage accounting. Distinguish measured execution from demo fixtures and hardware/production qualification. Do not commit local databases, model weights, dataset contents, credentials or generated verification output.

## Versions and releases

ModelAnvil uses [Semantic Versioning](https://semver.org/). One number covers the server, the web app, the desktop app, the self-host package and the `anvil` CLI. It lives in the one-line [VERSION](VERSION) file, and `python scripts/version.py check` (also run by the backend tests) fails if any package manifest disagrees with it.

- **Patch** (0.2.0 to 0.2.1): fixes only.
- **Minor** (0.2.0 to 0.3.0): new features, and while the version is below 1.0, changes that need a migration or break an API field.
- **Major**: after 1.0, anything that breaks the API, the CLI or stored data without an automatic migration.

To cut a release:

1. Make sure `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) describes everything since the last release.
2. Write `docs/releases/<version>.md`, the summary people see above the changelog on the release page: which file to download, how to open it the first time, what they can do now, and known limits. Use only sentences the [claims page](docs/product/claims.md) allows. A release without this file stops with an error.
3. Make sure `testdata/releases/` has a sample of the version before this one. A sample is a small made-up workspace, filled by that version's own code, and the tests upgrade it with yours. A release without it stops with an error. To make one after `v0.3.0` was published:

   ```sh
   git worktree add /tmp/v0.3.0 v0.3.0
   python scripts/upgrade_sample.py build --app /tmp/v0.3.0 --out testdata/releases/0.3.0
   createdb sample   # an empty PostgreSQL database with the pgvector extension available
   DATABASE_ENGINE=postgresql DATABASE_NAME=sample DATABASE_USER=$USER python scripts/upgrade_sample.py build --app /tmp/v0.3.0 --out testdata/releases/0.3.0
   ```

   Never change a sample after it is stored: it stands for what people have.
4. Run `python scripts/version.py bump minor` (or `patch`, `major`, or an exact version such as `1.0.0-rc.1`). It writes the new version into `VERSION` and every package, and turns the Unreleased section into the new version's section with today's date.
5. Open a pull request with that change and merge it.

That merge is the only way to start a release. The Desktop workflow then:

1. checks that the commit is on `main`, came in through a pull request and passed every required check, and that the versions and changelog agree,
2. builds the packages for each platform, without access to any key,
3. waits until a reviewer approves the signing, in the run on the Actions page,
4. signs the packages, creates the tag `vX.Y.Z` and publishes the release with the summary and changelog.

If something fails, nothing is published. Fix the cause and run the Desktop workflow by hand on `main` to finish. Run by hand on another branch, it only makes test builds with a throwaway key.

Once the release is published:

- Installed desktop apps find the new version within six hours (or from **Check for updates…** in the tray) and offer to restart into it. [desktop/README.md](desktop/README.md#how-a-release-is-signed) explains how updates are signed, how the key is changed, and what to do in an emergency.
- The web app's **About** panel, `GET /api/v1/updates/`, `python manage.py check_updates` and `anvil version --check` report that a newer version is out. The server asks GitHub's latest-release API at most every six hours, only when asked. `MODELANVIL_OFFLINE=1` or `MODELANVIL_UPDATE_CHECK=0` turns the check off, and `MODELANVIL_UPDATE_FEED` points it at another https feed.
- Self-host operators build the tagged version with `scripts/build_selfhost_release.py` and run the controller's `upgrade` ([docs/self-host-install.md](docs/self-host-install.md)).

A pre-release version (`1.0.0-rc.1`) is published as a GitHub pre-release; installed apps ignore pre-releases.

### Who can release

Anyone can prepare the pull request. Only a reviewer of the `release` environment can let it be signed. The workflow makes the tag. The repository owner is the only person who can go around this route, and only to repair something, such as deleting a tag that a stopped release left behind.

GitHub enforces this with settings that the owner makes once:

- **Settings > Environments > `release`**: required reviewers (the people who may approve a release), deployment branches limited to `main`, and administrators not allowed to bypass. It holds every signing secret; the repository itself holds none. The workflow stops if this environment is missing, has no reviewer or accepts other branches.
- **Settings > Environments > `release-tag`**: deployment branches limited to `main`, no reviewer. It holds `RELEASE_TAG_KEY`, the private half of a deploy key with write access.
- **Settings > Rules > Rulesets**: a tag ruleset for `v*` and `desktop-v*` that restricts creating, updating and deleting them. Its bypass list has the repository administrators and deploy keys.

## License

Contributions are licensed under the repository's [Apache License 2.0](LICENSE), as described in section 5 of the license. Dataset and model licenses remain separate from the software license.
