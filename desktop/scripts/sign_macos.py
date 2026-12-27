"""Sign and notarize the finished Mac app. Runs in the signing job, with Apple's own tools only.

    python3 desktop/scripts/sign_macos.py --identity "Developer ID Application: Name (TEAMID)" DIR

DIR holds the unsigned packages of a build. This unpacks the app archive, signs
every Mach-O file inside it, signs the app, has Apple notarize it, and writes
the app archive and the disk image again from the signed app. The update
signature comes after this, because it covers the bytes written here.

Notarization rejects an app with any unsigned code, and the bundled Python
runtime and its packages carry hundreds of Mach-O files (.so, .dylib and the
interpreter). Each one is signed with the hardened runtime and a secure
timestamp. The interpreters get python.entitlements.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import release  # noqa: E402 - this folder is only on the path when a script here runs

DESKTOP = Path(__file__).resolve().parent.parent
ENTITLEMENTS = DESKTOP / "src-tauri" / "python.entitlements"
# Thin 32/64-bit and fat (universal) Mach-O headers, in either byte order.
MACHO_MAGIC = {
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
}


def is_macho(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as handle:
        header = handle.read(8)
    if header[:4] not in MACHO_MAGIC:
        return False
    if header[:4] == b"\xca\xfe\xba\xbe":
        # Java class files share the fat magic; their next field (version) is
        # large, while a fat header's architecture count is small.
        return int.from_bytes(header[4:8], "big") < 20
    return True


def is_interpreter(path: Path) -> bool:
    return path.parent.name == "bin" and path.name.startswith("python")


def find_code(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if is_macho(path))


def codesign_command(path: Path, identity: str) -> list[str]:
    command = [
        "codesign",
        "--force",
        "--timestamp",
        "--options",
        "runtime",
        "--sign",
        identity,
    ]
    if is_interpreter(path):
        command += ["--entitlements", str(ENTITLEMENTS)]
    return command + [str(path)]


def notary_credentials(env: dict[str, str]) -> list[str]:
    """notarytool's sign-in: an App Store Connect API key, or an Apple ID."""
    names = ("APPLE_API_KEY_PATH", "APPLE_API_KEY", "APPLE_API_ISSUER")
    if all(env.get(name) for name in names):
        return ["--key", env[names[0]], "--key-id", env[names[1]], "--issuer", env[names[2]]]
    names = ("APPLE_ID", "APPLE_PASSWORD", "APPLE_TEAM_ID")
    if all(env.get(name) for name in names):
        return ["--apple-id", env[names[0]], "--password", env[names[1]], "--team-id", env[names[2]]]
    raise release.ReleaseError(
        "There are no notarization credentials. Add APPLE_API_KEY, APPLE_API_ISSUER and APPLE_API_KEY_P8 "
        "(or APPLE_ID, APPLE_PASSWORD and APPLE_TEAM_ID) to the release environment."
    )


def run(*command: str) -> None:
    # Name the tool only: the arguments of notarytool can hold a password.
    print(f"running {' '.join(command[:2])}", flush=True)
    result = subprocess.run(command)
    if result.returncode:
        raise release.ReleaseError(f"{command[0]} failed.")


def sign_code(app: Path, identity: str, jobs: int) -> None:
    """Sign what is inside first, then the app around it."""
    main_program = app / "Contents" / "MacOS"
    files = [path for path in find_code(app) if main_program not in path.parents]

    def sign(path: Path) -> subprocess.CompletedProcess:
        return subprocess.run(codesign_command(path, identity), capture_output=True, text=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for path, result in zip(files, pool.map(sign, files), strict=True):
            if result.returncode:
                raise release.ReleaseError(f"codesign refused {path.relative_to(app)}: {result.stderr.strip()}")
    print(f"Signed {len(files)} files inside {app.name}")
    run(*codesign_command(app, identity))
    run("codesign", "--verify", "--deep", "--strict", str(app))


def notarize(path: Path, credentials: list[str]) -> None:
    run("xcrun", "notarytool", "submit", str(path), "--wait", *credentials)


def write_disk_image(name: str, folder: Path, image: Path, tries: int = 3) -> None:
    """hdiutil sometimes finds its own new image busy on GitHub's Macs, so that failure is tried again."""
    command = ["hdiutil", "create", "-volname", name, "-srcfolder", str(folder), "-format", "ULMO", "-ov", str(image)]
    for left in reversed(range(tries)):
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode == 0:
            return
        if "Resource busy" not in done.stderr or not left:
            raise release.ReleaseError(f"hdiutil could not write {image.name}: {done.stderr.strip()}")
        time.sleep(15)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("folder")
    args = parser.parse_args(argv)
    folder = Path(args.folder)
    try:
        credentials = notary_credentials(dict(os.environ))
        archives, images = sorted(folder.glob("*.app.tar.gz")), sorted(folder.glob("*.dmg"))
        if len(archives) != 1 or len(images) != 1:
            raise release.ReleaseError(f"{folder} must hold one app archive and one disk image.")
        with tempfile.TemporaryDirectory() as work:
            stage = Path(work) / "stage"
            stage.mkdir()
            run("tar", "-xzf", str(archives[0]), "-C", str(stage))
            app = next(stage.glob("*.app"))
            sign_code(app, args.identity, args.jobs)
            upload = Path(work) / "app.zip"
            run("ditto", "-c", "-k", "--keepParent", str(app), str(upload))
            notarize(upload, credentials)
            run("xcrun", "stapler", "staple", str(app))
            release.pack_app(app, archives[0])
            (stage / "Applications").symlink_to("/Applications")
            # ULMO is LZMA: smaller, and opens on macOS 10.15 and later.
            write_disk_image(app.stem, stage, images[0])
            run("codesign", "--force", "--timestamp", "--sign", args.identity, str(images[0]))
            notarize(images[0], credentials)
            run("xcrun", "stapler", "staple", str(images[0]))
            run("spctl", "--assess", "--type", "execute", "--verbose", str(app))
    except (release.ReleaseError, StopIteration) as error:
        print(f"error: {error or 'the archive holds no app'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
