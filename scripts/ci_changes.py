"""Decide which slow CI jobs a change needs.

    python scripts/ci_changes.py --base <sha>      # a pull request
    python scripts/ci_changes.py --all             # main: build everything

Prints `desktop=true|false` and `images=<JSON matrix>` in the format of
$GITHUB_OUTPUT. The tests, linters and browser journeys always run; only the
installer builds and the image builds are chosen here. Pushes to main build
everything, so nothing is released from a commit that skipped a build.
"""
import argparse
import json
import subprocess

IMAGES = [
    {'name': 'api', 'file': 'deploy/production/Dockerfile', 'target': 'api'},
    {'name': 'web', 'file': 'deploy/production/Dockerfile', 'target': 'web'},
    {'name': 'runner', 'file': 'deploy/runner/Dockerfile', 'target': 'runner'},
    {'name': 'runner-gpu', 'file': 'deploy/runner/Dockerfile', 'target': 'runner-gpu'},
]
# A change to how CI itself works runs everything.
CI = ('.github/workflows/ci.yml', '.github/actions/', 'scripts/ci_changes.py')
# Entries ending in "/" match a directory, others match the start of the path.
DESKTOP = CI + ('desktop/', 'modelanvil/desktop', 'requirements', 'web/package.json', 'web/package-lock.json', 'VERSION')
# Both image files copy these; the web files only end up in the api and web images.
SERVER = CI + ('deploy/production/', 'deploy/runner/', '.dockerignore', 'requirements', 'manage.py', 'modelanvil/',
               'contracts/', 'catalog/', 'VERSION', 'LICENSE', 'NOTICE')
WEB = SERVER + ('web/', 'design/', 'scripts/')


def matches(paths, prefixes):
    return any(path.startswith(prefixes) for path in paths)


def plan(paths):
    """What to build for a list of changed paths."""
    if matches(paths, SERVER):
        images = IMAGES
    elif matches(paths, WEB):
        images = [image for image in IMAGES if image['file'] == 'deploy/production/Dockerfile']
    else:
        images = []
    return {'desktop': matches(paths, DESKTOP), 'images': images}


def changed_paths(base):
    """Paths changed since the branch left `base`; a rename counts under both names."""
    diff = subprocess.run(['git', 'diff', '--name-only', '--no-renames', '-z', f'{base}...HEAD'],
                          check=True, capture_output=True, text=True).stdout
    return [path for path in diff.split('\0') if path]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument('--base', help='commit the pull request merges into')
    chosen.add_argument('--all', action='store_true', help='build everything')
    args = parser.parse_args()
    result = {'desktop': True, 'images': IMAGES} if args.all else plan(changed_paths(args.base))
    print(f"desktop={'true' if result['desktop'] else 'false'}")
    print(f"images={json.dumps(result['images'])}")


if __name__ == '__main__':
    main()
