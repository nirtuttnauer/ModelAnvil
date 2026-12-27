"""Release plumbing for the desktop app: version, updater config, hashes, signatures, manifests.

    python desktop/scripts/release.py config --out desktop/build/release.conf.json
    python desktop/scripts/release.py collect --out desktop/dist
    python desktop/scripts/release.py seal desktop/dist
    python desktop/scripts/release.py check --digest SHA256 DIR
    python desktop/scripts/release.py sign --tag v1.2.3 --previous DIR DIR

Building and signing are apart. The build jobs hold no secret: `config` writes
the Tauri overlay (the version from the release tag, the public update key and
the address of the update list), `collect` gathers the unsigned packages under
versioned names, and `seal` writes SHA256SUMS and prints that file's own hash,
which travels to the next job outside the files themselves.

The signing jobs start with `check`, which refuses a file that is missing,
added or changed since the build. `sign` then signs the packages for the app's
updater and writes its update lists, `latest.json` and `latest-<key>.json`.
See "How a release is signed" in desktop/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))

import update_signature  # noqa: E402 - this folder is only on the path when a script here runs

DESKTOP = Path(__file__).resolve().parent.parent
BUNDLE = DESKTOP / "src-tauri" / "target" / "release" / "bundle"
TAG_PATTERN = re.compile(r"^(?:desktop-)?v(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)$")

# File name pattern -> updater targets, in the form the updater looks up:
# "{os}-{arch}-{installer}", then "{os}-{arch}" as a fallback.
TARGETS = (
    (re.compile(r"_aarch64\.app\.tar\.gz$"), ("darwin-aarch64-app", "darwin-aarch64")),
    (re.compile(r"_x64\.app\.tar\.gz$"), ("darwin-x86_64-app", "darwin-x86_64")),
    (re.compile(r"_x64-setup\.exe$"), ("windows-x86_64-nsis", "windows-x86_64")),
    (re.compile(r"_x64_[A-Za-z-]+\.msi$"), ("windows-x86_64-msi",)),
    (re.compile(r"_amd64\.deb$"), ("linux-x86_64-deb",)),
    (re.compile(r"\.x86_64\.rpm$"), ("linux-x86_64-rpm",)),
)
INSTALLER_GLOBS = (
    "dmg/*.dmg",
    "nsis/*.exe",
    "msi/*.msi",
    "deb/*.deb",
    "rpm/*.rpm",
    "appimage/*.AppImage",
)


SUMS = "SHA256SUMS"
# The first update key. Apps up to 0.2.1 read latest.json and trust only this one.
FIRST_KEY = "3649BDBF35DF5F9E"


class ReleaseError(Exception):
    pass


def manifest_name(key_id: str) -> str:
    """The update list for apps that trust this key, so a new key never strands apps that still have the old one."""
    return f"latest-{key_id}.json"


def version_from_tag(tag: str | None) -> str | None:
    match = TAG_PATTERN.match(tag or "")
    return match.group(1) if match else None


def default_endpoint(repository: str | None, key_id: str) -> str | None:
    if not repository:
        return None
    return f"https://github.com/{repository}/releases/latest/download/{manifest_name(key_id)}"


def updater_settings(env: dict[str, str]) -> dict | None:
    """The updater block, or None when no public key is configured. The private key never comes near a build."""
    pubkey = env.get("MODELANVIL_UPDATER_PUBKEY", "").strip()
    if not pubkey:
        return None
    if env.get("TAURI_SIGNING_PRIVATE_KEY", "").strip():
        raise ReleaseError(
            "TAURI_SIGNING_PRIVATE_KEY is set in a build. Builds run downloaded code, so the key belongs only in the signing job."
        )
    try:
        key = update_signature.read_public(pubkey)
    except update_signature.SignatureError as error:
        raise ReleaseError(f"MODELANVIL_UPDATER_PUBKEY: {error}") from None
    endpoint = env.get("MODELANVIL_UPDATER_ENDPOINT", "").strip() or default_endpoint(
        env.get("GITHUB_REPOSITORY"), key.name
    )
    if not endpoint:
        raise ReleaseError(
            "Set MODELANVIL_UPDATER_ENDPOINT, or run in GitHub Actions so the release URL is known."
        )
    if not endpoint.startswith("https://"):
        raise ReleaseError(f"The update endpoint must use https: {endpoint}")
    return {
        "pubkey": pubkey,
        "endpoints": [endpoint],
        # The version is part of what is signed, so an old release can't be offered as a new one.
        "requireSignedVersion": True,
        # Show the installer's progress bar, but ask nothing.
        "windows": {"installMode": "passive"},
    }


def previous_key(env: dict[str, str]) -> str | None:
    """The key before this one, while people may still have to go back to a release signed with it."""
    previous = env.get("MODELANVIL_UPDATER_PREVIOUS_PUBKEY", "").strip()
    if not previous:
        return None
    try:
        update_signature.read_public(previous)
    except update_signature.SignatureError as error:
        raise ReleaseError(f"MODELANVIL_UPDATER_PREVIOUS_PUBKEY: {error}") from None
    return None if previous == env.get("MODELANVIL_UPDATER_PUBKEY", "").strip() else previous


DEFAULT_TIMESTAMP_URL = "http://timestamp.digicert.com"
AZURE_SIGNING = (
    "AZURE_SIGNING_ENDPOINT",
    "AZURE_SIGNING_ACCOUNT",
    "AZURE_SIGNING_PROFILE",
)
AZURE_CREDENTIALS = ("AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET", "AZURE_TENANT_ID")


def windows_sign_command(env: dict[str, str]) -> str | None:
    """The Azure Artifact Signing command, with %1 for the file, if configured."""
    values = {
        name: env.get(name, "").strip() for name in AZURE_SIGNING + AZURE_CREDENTIALS
    }
    present = [name for name, value in values.items() if value]
    if not present:
        return None
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ReleaseError(
            "Azure Artifact Signing is partly configured; also set "
            + ", ".join(missing)
            + "."
        )
    return (
        f"artifact-signing-cli -e {values['AZURE_SIGNING_ENDPOINT']} -a {values['AZURE_SIGNING_ACCOUNT']} "
        f"-c {values['AZURE_SIGNING_PROFILE']} -d ModelAnvil %1"
    )


def windows_signing(env: dict[str, str]) -> dict | None:
    """How to sign for Windows, or None when no certificate is configured.

    Azure Artifact Signing wins over a certificate file. A certificate file is
    imported by CI, which then sets WINDOWS_CERTIFICATE_THUMBPRINT.
    """
    command = windows_sign_command(env)
    if command:
        return {"signCommand": command}
    thumbprint = env.get("WINDOWS_CERTIFICATE_THUMBPRINT", "").strip()
    if thumbprint:
        return {
            "certificateThumbprint": thumbprint,
            "digestAlgorithm": "sha256",
            "timestampUrl": env.get("WINDOWS_TIMESTAMP_URL", "").strip()
            or DEFAULT_TIMESTAMP_URL,
        }
    return None


def command_sign_windows(args: argparse.Namespace) -> int:
    """Sign the finished Windows installers. Runs in the signing job, on files the build made."""
    env = dict(os.environ)
    command = windows_sign_command(env)
    settings = windows_signing(env)
    if not settings:
        raise ReleaseError("Windows signing is turned on, but there is no certificate in this job.")
    for name in args.files:
        if command:
            parts = [part if part != "%1" else name for part in command.split()]
        else:
            parts = [
                "signtool",
                "sign",
                "/sha1",
                settings["certificateThumbprint"],
                "/fd",
                "sha256",
                "/tr",
                settings["timestampUrl"],
                "/td",
                "sha256",
                name,
            ]
        subprocess.run(parts, check=True)
        print(f"signed {name}")
    return 0


def build_config(env: dict[str, str]) -> dict:
    overlay: dict = {}
    # CI passes the release tag explicitly when it builds a release from main;
    # a pushed tag is the other way to build one.
    version = version_from_tag(
        env.get("MODELANVIL_RELEASE_TAG")
        or (
            env.get("GITHUB_REF_NAME")
            if env.get("GITHUB_REF_TYPE", "tag") == "tag"
            else None
        )
    )
    if version:
        overlay["version"] = version
    updater = updater_settings(env)
    if updater:
        overlay["plugins"] = {"updater": updater}
        previous = previous_key(env)
        if previous:
            overlay["plugins"]["modelanvil"] = {"previousPubkeys": [previous]}
    return overlay


def write_github_output(values: dict[str, str]) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def command_config(args: argparse.Namespace) -> int:
    overlay = build_config(dict(os.environ))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(overlay, indent=2) + "\n", encoding="utf-8")
    updater = overlay.get("plugins", {}).get("updater")
    print(f"version: {overlay.get('version', 'from tauri.conf.json')}")
    print(f"updates: {'checked with key ' + update_signature.read_public(updater['pubkey']).name if updater else 'off (no public update key)'}")
    write_github_output({"config": str(out), "updater": "true" if updater else "false"})
    return 0


def app_version() -> str:
    config = json.loads(
        (DESKTOP / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
    )
    return config["version"]


def mac_arch() -> str:
    return "aarch64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"


def pack_app(app: Path, target: Path) -> None:
    """The archive the updater unpacks on a Mac: the .app folder, gzipped, without Finder's extra files."""
    subprocess.run(
        ["tar", "-czf", str(target.resolve()), app.name],
        cwd=app.parent, check=True, env={**os.environ, "COPYFILE_DISABLE": "1"},
    )


def collect(bundle: Path, out: Path, version: str, arch: str | None = None) -> list[Path]:
    """Copy the unsigned packages out of Tauri's folders into one folder."""
    out.mkdir(parents=True, exist_ok=True)
    collected: list[Path] = []
    for pattern in INSTALLER_GLOBS:
        for source in sorted(bundle.glob(pattern)):
            shutil.copy2(source, out / source.name)
            collected.append(out / source.name)
    # Give the Mac app archive the version and architecture so releases for each can sit side by side.
    for app in sorted(bundle.glob("macos/*.app")):
        target = out / f"{app.stem}_{version}_{arch or mac_arch()}.app.tar.gz"
        pack_app(app, target)
        collected.append(target)
    return collected


def command_collect(args: argparse.Namespace) -> int:
    files = collect(Path(args.bundle), Path(args.out), args.version or app_version())
    if not files:
        print(f"No installers found under {args.bundle}", file=sys.stderr)
        return 1
    for path in files:
        print(path)
    return 0


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seal(folder: Path) -> str:
    """Write SHA256SUMS for every file and return the hash of that list."""
    files = sorted(path for path in folder.iterdir() if path.name != SUMS)
    if not files or any(not path.is_file() for path in files):
        raise ReleaseError(f"{folder} must hold the packages and nothing else.")
    (folder / SUMS).write_text("".join(f"{file_hash(path)}  {path.name}\n" for path in files), encoding="utf-8", newline="\n")
    return file_hash(folder / SUMS)


def check(folder: Path, digest: str) -> list[Path]:
    """The packages of a sealed folder, or an error when anything changed since it was sealed."""
    sums = folder / SUMS
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or not sums.is_file() or file_hash(sums) != digest:
        raise ReleaseError(f"{folder}: the list of hashes is not the one the build made.")
    expected = dict(reversed(line.split("  ", 1)) for line in sums.read_text(encoding="utf-8").splitlines())
    found = {path.name for path in folder.iterdir()} - {SUMS}
    if found != set(expected):
        raise ReleaseError(f"{folder}: files were added or removed after the build: {', '.join(sorted(found ^ set(expected)))}.")
    changed = [name for name in sorted(expected) if (folder / name).is_symlink() or file_hash(folder / name) != expected[name]]
    if changed:
        raise ReleaseError(f"{folder}: changed after the build: {', '.join(changed)}.")
    return [folder / name for name in sorted(expected)]


def command_seal(args: argparse.Namespace) -> int:
    digest = seal(Path(args.folder))
    print((Path(args.folder) / SUMS).read_text(encoding="utf-8") + f"list: {digest}")
    write_github_output({"digest": digest})
    return 0


def command_check(args: argparse.Namespace) -> int:
    for path in check(Path(args.folder), args.digest):
        print(f"unchanged: {path.name}")
    return 0


def build_manifest(
    assets: Path,
    version: str,
    base_url: str,
    notes: str = "",
    pub_date: str | None = None,
) -> dict:
    platforms: dict[str, dict[str, str]] = {}
    for path in sorted(assets.iterdir()):
        if path.name.endswith(".sig") or not path.is_file():
            continue
        signature = path.with_name(path.name + ".sig")
        targets = next(
            (targets for regex, targets in TARGETS if regex.search(path.name)), None
        )
        if not targets or not signature.exists():
            continue
        entry = {
            "signature": signature.read_text(encoding="utf-8").strip(),
            "url": f"{base_url.rstrip('/')}/{quote(path.name)}",
        }
        for target in targets:
            platforms.setdefault(target, entry)
    if not platforms:
        raise ReleaseError(f"No signed update files in {assets}.")
    return {
        "version": version,
        "notes": notes,
        "pub_date": pub_date
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platforms": platforms,
    }


def signing_key(env: dict[str, str]) -> update_signature.PrivateKey:
    """The private key, once it is known to be one that this release's apps or the installed ones trust."""
    pubkey = env.get("MODELANVIL_UPDATER_PUBKEY", "").strip()
    if not pubkey:
        raise ReleaseError("The variable MODELANVIL_UPDATER_PUBKEY is not set, so nothing could check these signatures.")
    current, key, previous = update_signature.read_public(pubkey), update_signature.private_from(env), previous_key(env)
    if key.public == current:
        return key
    if previous and key.public == update_signature.read_public(previous):
        print(f"Bridge release: signed with {key.public.name}, and the app inside trusts {current.name} from now on.")
        return key
    raise ReleaseError(
        f"The private key is {key.public.name}, but MODELANVIL_UPDATER_PUBKEY is {current.name}. "
        "To change keys, follow \"Changing the update key\" in desktop/README.md."
    )


def sign_release(folder: Path, previous: Path | None, version: str, base_url: str, key: update_signature.PrivateKey,
                 notes: str = "", require: tuple[str, ...] = (), app_key: str = "") -> list[Path]:
    """Sign every update file and write the update lists. Returns the files that were added."""
    added = [
        update_signature.sign_file(path, key, version)
        for path in sorted(folder.iterdir())
        if any(regex.search(path.name) for regex, _ in TARGETS)
    ]
    manifest = build_manifest(folder, version, base_url, notes)
    missing = sorted(set(require) - set(manifest["platforms"]))
    if missing:
        raise ReleaseError(f"No update file for {', '.join(missing)}.")
    # In a bridge release the app inside already reads its new key's list, so that one exists from the start.
    names = {manifest_name(key.public.name), manifest_name(app_key or key.public.name)}
    if key.public.name == FIRST_KEY:
        names.add("latest.json")
    for name in sorted(names):
        (folder / name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        added.append(folder / name)
    # Apps that still trust an older key keep the list that leads them to the bridge release.
    for source in sorted(previous.glob("latest*.json")) if previous else []:
        if source.name not in names:
            shutil.copyfile(source, folder / source.name)
            added.append(folder / source.name)
    if not (folder / "latest.json").exists():
        raise ReleaseError(
            f"latest.json is missing. Apps that trust the first key {FIRST_KEY} need the copy from the last release."
        )
    return added


def command_sign(args: argparse.Namespace) -> int:
    version = version_from_tag(args.tag)
    if not version:
        raise ReleaseError(f"Can't tell the version from tag {args.tag!r}.")
    base_url = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/releases/download/{args.tag}"
    added = sign_release(Path(args.folder), Path(args.previous) if args.previous else None, version, base_url,
                         signing_key(dict(os.environ)), args.notes, tuple(args.require),
                         update_signature.read_public(os.environ["MODELANVIL_UPDATER_PUBKEY"]).name)
    for path in added:
        print(path.name)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config", help="write the Tauri config overlay")
    config.add_argument("--out", required=True)
    config.set_defaults(run=command_config)
    gather = commands.add_parser("collect", help="gather installers and update files")
    gather.add_argument("--bundle", default=str(BUNDLE))
    gather.add_argument("--out", required=True)
    gather.add_argument("--version")
    gather.set_defaults(run=command_collect)
    sealing = commands.add_parser("seal", help="write the hashes of a folder of packages")
    sealing.add_argument("folder")
    sealing.set_defaults(run=command_seal)
    checking = commands.add_parser("check", help="refuse packages that changed since they were sealed")
    checking.add_argument("--digest", required=True)
    checking.add_argument("folder")
    checking.set_defaults(run=command_check)
    signing = commands.add_parser("sign", help="sign packages for the updater and write its lists")
    signing.add_argument("folder")
    signing.add_argument("--tag", required=True)
    signing.add_argument("--previous", help="folder with the last release's latest*.json")
    signing.add_argument("--notes", default="")
    signing.add_argument("--require", action="append", default=[], help="fail unless this updater target is present")
    signing.set_defaults(run=command_sign)
    sign_windows = commands.add_parser(
        "sign-windows", help="sign the Windows installers"
    )
    sign_windows.add_argument("files", nargs="+")
    sign_windows.set_defaults(run=command_sign_windows)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ReleaseError, update_signature.SignatureError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
