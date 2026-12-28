"""Show, check and bump ModelAnvil's version.

    python scripts/version.py show
    python scripts/version.py check            # every package carries VERSION
    python scripts/version.py bump minor       # or major, patch, or 1.4.0
    python scripts/version.py notes 0.3.0      # its release page: the written summary, then the CHANGELOG section
    python scripts/version.py tag-check v0.2.0 # a release tag matches VERSION, and this commit is on main

The repository's one-line VERSION file is the single source. `bump` writes
the new version into VERSION and every package manifest (web, desktop app,
Rust crate, anvil CLI), and turns CHANGELOG.md's "Unreleased" section into the
new version's section with today's date.

Every release needs a written summary, docs/releases/<version>.md, for people who
download the app: which file to take, how to open it, what is new, known limits.
`bump`, `notes` and `tag-check` stop when it is missing.

Every release is also tested against workspaces of the versions before it. `bump` and `tag-check` stop when
testdata/releases/ has no sample of one of them; scripts/upgrade_sample.py makes it.
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = ROOT / 'VERSION'
CHANGELOG = ROOT / 'CHANGELOG.md'
SUMMARIES = ROOT / 'docs' / 'releases'
SAMPLES = ROOT / 'testdata' / 'releases'
SEMVER = re.compile(r'^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$')
TAG = re.compile(r'^(?:desktop-)?v(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)$')
REPO_URL = 'https://github.com/nirtuttnauer/ModelAnvil'


class VersionError(Exception):
    pass


def _json_version(path: str, *, lock: bool = False):
    """Reader and writer for "version" in a package.json (and its lockfile's root package)."""
    file = ROOT / path

    def read() -> str:
        return json.loads(file.read_text(encoding='utf-8'))['version']

    def write(version: str) -> None:
        text = file.read_text(encoding='utf-8')
        # Replace in place so formatting and key order stay as npm wrote them.
        text = re.sub(r'^(  "version": ")[^"]+(")', rf'\g<1>{version}\g<2>', text, count=1, flags=re.M)
        if lock:
            text = re.sub(r'(\n    "": \{\n(?:      .*\n)*?      "version": ")[^"]+(")', rf'\g<1>{version}\g<2>', text, count=1)
        file.write_text(text, encoding='utf-8')

    def read_all() -> list[str]:
        data = json.loads(file.read_text(encoding='utf-8'))
        found = [data['version']]
        if lock:
            found.append(data['packages']['']['version'])
        return found

    return path, read_all, write


def _regex_version(path: str, pattern: str):
    """Reader and writer for a version matched by a regex with one group around it."""
    file = ROOT / path
    regex = re.compile(pattern, re.M)

    def read_all() -> list[str]:
        match = regex.search(file.read_text(encoding='utf-8'))
        if not match:
            raise VersionError(f'No version found in {path}.')
        return [match.group(2)]

    def write(version: str) -> None:
        text = file.read_text(encoding='utf-8')
        text, count = regex.subn(lambda m: m.group(1) + version + m.group(3), text, count=1)
        if not count:
            raise VersionError(f'No version found in {path}.')
        file.write_text(text, encoding='utf-8')

    return path, read_all, write


TARGETS = [
    _json_version('web/package.json'),
    _json_version('web/package-lock.json', lock=True),
    _json_version('desktop/package.json'),
    _json_version('desktop/package-lock.json', lock=True),
    _json_version('desktop/src-tauri/tauri.conf.json'),
    _regex_version('desktop/src-tauri/Cargo.toml', r'(\[package\]\nname = "modelanvil-desktop"\nversion = ")([^"]+)(")'),
    _regex_version('desktop/src-tauri/Cargo.lock', r'(name = "modelanvil-desktop"\nversion = ")([^"]+)(")'),
    _regex_version('cli/pyproject.toml', r'(^\[project\]\nname = "modelanvil-cli"\nversion = ")([^"]+)(")'),
    _regex_version('cli/src/modelanvil_cli/__init__.py', r'(^__version__ = ")([^"]+)(")'),
]


def read_version() -> str:
    lines = VERSION_FILE.read_text(encoding='utf-8').splitlines()
    if len(lines) != 1 or not SEMVER.match(lines[0]):
        raise VersionError('VERSION must be one line holding a semantic version such as 1.2.3.')
    return lines[0]


def mismatches(version: str) -> list[str]:
    problems = []
    for path, read_all, _ in TARGETS:
        for found in read_all():
            if found != version:
                problems.append(f'{path} says {found}')
    return problems


def next_version(current: str, part: str) -> str:
    if SEMVER.match(part):
        return part
    major, minor, patch = (int(x) for x in SEMVER.match(current).groups()[:3])
    if part == 'major':
        return f'{major + 1}.0.0'
    if part == 'minor':
        return f'{major}.{minor + 1}.0'
    if part == 'patch':
        return f'{major}.{minor}.{patch + 1}'
    raise VersionError('Bump major, minor, patch, or give a version such as 1.2.3.')


def changelog_notes(version: str, text: str | None = None) -> str:
    text = CHANGELOG.read_text(encoding='utf-8') if text is None else text
    match = re.search(rf'^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|^\[[^\]]+\]: |\Z)', text, re.M | re.S)
    if not match:
        raise VersionError(f'CHANGELOG.md has no "## [{version}]" section.')
    return match.group(1).strip()


def release_summary(version: str, folder: Path | None = None) -> str:
    """The summary written for people who download this version."""
    file = (folder or SUMMARIES) / f'{version}.md'
    text = file.read_text(encoding='utf-8').strip() if file.is_file() else ''
    if not text:
        raise VersionError(f'Version {version} has no release summary. Write docs/releases/{version}.md: which file to '
                           'download, how to open it the first time, what people can do now, and known limits.')
    return text


def previous_releases(version: str, text: str | None = None) -> list[str]:
    """Published versions before this one, newest first. Upgrades are supported from 0.2.0 on."""
    text = CHANGELOG.read_text(encoding='utf-8') if text is None else text
    listed = [name for name in re.findall(r'^## \[([^\]]+)\]', text, re.M) if SEMVER.match(name)]
    earlier = listed[listed.index(version) + 1:] if version in listed else listed
    return [name for name in earlier if tuple(int(part) for part in SEMVER.match(name).groups()[:3]) >= (0, 2, 0)]


def check_upgrade_samples(version: str, folder: Path | None = None) -> None:
    """Fail unless people on every earlier version are covered by the upgrade tests."""
    for previous in previous_releases(version):
        for database in ('sqlite', 'postgresql'):
            if not all(((folder or SAMPLES) / previous / database / name).is_file() for name in ('manifest.json', 'sample.tar.xz')):
                raise VersionError(f'There is no {database} sample of version {previous}, so nobody has tested upgrading from it. Make it with '
                                   f'scripts/upgrade_sample.py as CONTRIBUTING.md describes, and merge it before releasing {version}.')


def release_notes(version: str) -> str:
    """The release page: the written summary, then every change from the changelog."""
    return f'{release_summary(version)}\n\n## Every change\n\n{changelog_notes(version)}'


def release_changelog(text: str, previous: str, version: str, today: str) -> str:
    """Turn the Unreleased section into the new version's, and fix the compare links."""
    heading = re.search(r'^## \[Unreleased\][^\n]*\n', text, re.M)
    if not heading:
        raise VersionError('CHANGELOG.md has no "## [Unreleased]" section.')
    body = changelog_notes('Unreleased', text)
    if not body:
        raise VersionError('The Unreleased section of CHANGELOG.md is empty. Describe the changes first.')
    text = text[:heading.start()] + f'## [Unreleased]\n\n## [{version}] - {today}\n' + text[heading.end():]
    text = re.sub(r'^\[Unreleased\]: .*$', f'[Unreleased]: {REPO_URL}/compare/v{version}...HEAD', text, count=1, flags=re.M)
    link = f'[{version}]: {REPO_URL}/compare/v{previous}...v{version}'
    text = re.sub(r'^(\[Unreleased\]: .*)$', lambda m: m.group(1) + '\n' + link, text, count=1, flags=re.M)
    return text


def command_show(args) -> int:
    print(read_version())
    return 0


def command_check(args) -> int:
    version = read_version()
    problems = mismatches(version)
    if problems:
        print(f'VERSION is {version}, but ' + '; '.join(problems) + '. Run scripts/version.py bump ' + version, file=sys.stderr)
        return 1
    changelog_notes(version)
    print(f'{version}: all packages match and CHANGELOG.md has its section.')
    return 0


def command_bump(args) -> int:
    current = read_version()
    version = next_version(current, args.part)
    if version == current and not mismatches(version):
        raise VersionError(f'Already at {version}.')
    if version != current:
        release_summary(version)
        check_upgrade_samples(version)
    today = args.date or datetime.date.today().isoformat()
    if not args.no_changelog and version != current:
        CHANGELOG.write_text(release_changelog(CHANGELOG.read_text(encoding='utf-8'), current, version, today), encoding='utf-8')
    VERSION_FILE.write_text(version + '\n', encoding='utf-8')
    for _, _, write in TARGETS:
        write(version)
    print(f'{current} -> {version}. Commit and merge; CI then builds v{version}, waits for your approval to sign it, and publishes the release.')
    return 0


def command_notes(args) -> int:
    print(release_notes(args.version or read_version()))
    return 0


def git(*arguments: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(['git', *arguments], cwd=cwd or ROOT, capture_output=True, text=True)


def tag_commit(tag: str, cwd: Path | None = None) -> str | None:
    result = git('rev-parse', '-q', '--verify', f'refs/tags/{tag}^{{commit}}', cwd=cwd)
    return result.stdout.strip() if result.returncode == 0 else None


def check_on_main(commit: str = 'HEAD', cwd: Path | None = None) -> None:
    """Fail unless the commit is part of origin/main. When git can't tell, that is a failure too."""
    if git('rev-parse', '--is-shallow-repository', cwd=cwd).stdout.strip() != 'false':
        raise VersionError('This checkout does not have the full history, so it can\'t tell whether the commit is on main. '
                           'Fetch everything first: git fetch --unshallow origin main')
    if git('rev-parse', '-q', '--verify', 'refs/remotes/origin/main^{commit}', cwd=cwd).returncode:
        raise VersionError('This checkout does not know origin/main. Run: git fetch origin main')
    if git('merge-base', '--is-ancestor', commit, 'refs/remotes/origin/main', cwd=cwd).returncode:
        raise VersionError(f'{commit} is not on main. Releases are made only from commits that were merged to main.')


def check_tag(tag: str) -> str:
    """The tag, VERSION, every package and the release notes agree."""
    match = TAG.match(tag)
    if not match:
        raise VersionError(f'{tag} is not a release tag. Use vX.Y.Z.')
    version = read_version()
    if match.group(1) != version:
        raise VersionError(f'Tag {tag} does not match VERSION ({version}). Bump VERSION first, or tag v{version}.')
    problems = mismatches(version)
    if problems:
        raise VersionError('; '.join(problems))
    release_notes(version)
    check_upgrade_samples(version)
    return version


def command_tag_check(args) -> int:
    version = check_tag(args.tag)
    check_on_main()
    print(version)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('show').set_defaults(run=command_show)
    sub.add_parser('check').set_defaults(run=command_check)
    bump = sub.add_parser('bump')
    bump.add_argument('part', help='major, minor, patch, or an exact version')
    bump.add_argument('--date', help='release date for the changelog (default today)')
    bump.add_argument('--no-changelog', action='store_true', help='leave CHANGELOG.md alone')
    bump.set_defaults(run=command_bump)
    notes = sub.add_parser('notes')
    notes.add_argument('version', nargs='?')
    notes.set_defaults(run=command_notes)
    tag = sub.add_parser('tag-check')
    tag.add_argument('tag')
    tag.set_defaults(run=command_tag_check)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (VersionError, OSError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
