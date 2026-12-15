"""Release plumbing for the desktop app: version, updater config, update manifest.

    python desktop/scripts/release.py config --out desktop/build/release.conf.json
    python desktop/scripts/release.py collect --out desktop/dist
    python desktop/scripts/release.py manifest --assets DIR --out latest.json

`config` writes a Tauri config overlay for `tauri build --config`. A release
tag, `vX.Y.Z` (or the older `desktop-vX.Y.Z`), sets the app version. When the repository has an update
signing key (the TAURI_SIGNING_PRIVATE_KEY secret and the
MODELANVIL_UPDATER_PUBKEY variable), the overlay also turns on signed update
artifacts and gives the app the public key and the update endpoint. Without
them the build is the same as before and the app's update menu opens the
releases page.

`collect` copies the installers, and any update archives and signatures, out
of Tauri's bundle folders into one folder with versioned names, signing the
installers that Tauri itself leaves unsigned for the updater (deb and rpm).

`manifest` turns a folder of release assets into the latest.json that the app
reads from the newest published release.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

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


class ReleaseError(Exception):
    pass


def version_from_tag(tag: str | None) -> str | None:
    match = TAG_PATTERN.match(tag or "")
    return match.group(1) if match else None


def default_endpoint(repository: str | None) -> str | None:
    if not repository:
        return None
    return f"https://github.com/{repository}/releases/latest/download/latest.json"


def updater_settings(env: dict[str, str]) -> dict | None:
    """The updater block, or None when the repository has no signing key."""
    pubkey = env.get("MODELANVIL_UPDATER_PUBKEY", "").strip()
    has_key = bool(env.get("TAURI_SIGNING_PRIVATE_KEY", "").strip())
    if not pubkey and not has_key:
        return None
    if not pubkey:
        raise ReleaseError(
            "TAURI_SIGNING_PRIVATE_KEY is set but the MODELANVIL_UPDATER_PUBKEY variable is not. "
            "Add the public key that goes with it as a repository variable."
        )
    if not has_key:
        raise ReleaseError(
            "MODELANVIL_UPDATER_PUBKEY is set but the TAURI_SIGNING_PRIVATE_KEY secret is not available "
            "to this build. Add it as a repository secret."
        )
    endpoint = env.get("MODELANVIL_UPDATER_ENDPOINT", "").strip() or default_endpoint(
        env.get("GITHUB_REPOSITORY")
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
        # Show the installer's progress bar, but ask nothing.
        "windows": {"installMode": "passive"},
    }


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
    """bundle.windows settings for Authenticode signing, or None when unsigned.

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
    """Sign extra Windows executables (the bundled Python) like the app itself."""
    env = dict(os.environ)
    command = windows_sign_command(env)
    settings = windows_signing(env)
    if not settings:
        print("Windows signing is not configured; leaving files unsigned.")
        return 0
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
        overlay.setdefault("bundle", {})["createUpdaterArtifacts"] = True
        overlay["plugins"] = {"updater": updater}
    windows = windows_signing(env)
    if windows:
        overlay.setdefault("bundle", {})["windows"] = windows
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
    updates = "plugins" in overlay
    windows = overlay.get("bundle", {}).get("windows", {})
    windows_mode = (
        "Azure Artifact Signing"
        if "signCommand" in windows
        else "certificate"
        if windows
        else "off"
    )
    print(f"version: {overlay.get('version', 'from tauri.conf.json')}")
    print(f"signed updates: {'on' if updates else 'off (no update signing key)'}")
    print(f"Windows code signing: {windows_mode}")
    write_github_output(
        {
            "config": str(out),
            "updater": "true" if updates else "false",
            "windows_signing": "true" if windows else "false",
        }
    )
    return 0


def app_version() -> str:
    config = json.loads(
        (DESKTOP / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
    )
    return config["version"]


def mac_arch() -> str:
    import platform

    return "aarch64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"


def sign(path: Path) -> None:
    """Sign a file for the updater with the key in TAURI_SIGNING_PRIVATE_KEY."""
    npx = shutil.which("npx") or "npx"
    subprocess.run(
        [npx, "tauri", "signer", "sign", str(path.resolve())], cwd=DESKTOP, check=True
    )


def collect(
    bundle: Path,
    out: Path,
    version: str,
    sign_updates: bool,
    signer=sign,
    arch: str | None = None,
) -> list[Path]:
    arch = arch or mac_arch()
    out.mkdir(parents=True, exist_ok=True)
    collected: list[Path] = []
    for pattern in INSTALLER_GLOBS:
        for source in sorted(bundle.glob(pattern)):
            target = out / source.name
            shutil.copy2(source, target)
            collected.append(target)
            signature = source.with_name(source.name + ".sig")
            if signature.exists():
                shutil.copy2(signature, out / signature.name)
                collected.append(out / signature.name)
            elif sign_updates and any(
                regex.search(source.name) for regex, _ in TARGETS
            ):
                signer(target)
                collected.append(out / (target.name + ".sig"))
    # The macOS update archive is named after the app only; give it the
    # version and architecture so releases for each arch can sit side by side.
    for archive in sorted(bundle.glob("macos/*.app.tar.gz")):
        stem = archive.name[: -len(".app.tar.gz")]
        target = out / f"{stem}_{version}_{arch}.app.tar.gz"
        shutil.copy2(archive, target)
        collected.append(target)
        signature = archive.with_name(archive.name + ".sig")
        if signature.exists():
            shutil.copy2(signature, target.with_name(target.name + ".sig"))
            collected.append(target.with_name(target.name + ".sig"))
        elif sign_updates:
            signer(target)
            collected.append(target.with_name(target.name + ".sig"))
    return collected


def command_collect(args: argparse.Namespace) -> int:
    version = args.version or app_version()
    files = collect(
        Path(args.bundle),
        Path(args.out),
        version,
        args.sign or bool(os.environ.get("TAURI_SIGNING_PRIVATE_KEY")),
    )
    if not files:
        print(f"No installers found under {args.bundle}", file=sys.stderr)
        return 1
    for path in files:
        print(path)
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


def command_manifest(args: argparse.Namespace) -> int:
    tag = args.tag or os.environ.get("GITHUB_REF_NAME", "")
    version = args.version or version_from_tag(tag)
    if not version:
        raise ReleaseError(f"Can't tell the version from tag {tag!r}; pass --version.")
    base_url = (
        args.base_url
        or f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/releases/download/{tag}"
    )
    manifest = build_manifest(Path(args.assets), version, base_url, args.notes)
    missing = sorted(set(args.require) - set(manifest["platforms"]))
    if missing:
        raise ReleaseError(
            f"No signed update for {', '.join(missing)} in {args.assets}."
        )
    Path(args.out).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(", ".join(sorted(manifest["platforms"])))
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
    gather.add_argument(
        "--sign",
        action="store_true",
        help="sign update files even without the env key check",
    )
    gather.set_defaults(run=command_collect)
    manifest = commands.add_parser(
        "manifest", help="write latest.json from release assets"
    )
    manifest.add_argument("--assets", required=True)
    manifest.add_argument("--out", required=True)
    manifest.add_argument("--tag")
    manifest.add_argument("--version")
    manifest.add_argument("--base-url")
    manifest.add_argument("--notes", default="")
    manifest.add_argument(
        "--require",
        action="append",
        default=[],
        help="fail unless this updater target is present",
    )
    manifest.set_defaults(run=command_manifest)
    sign_windows = commands.add_parser(
        "sign-windows", help="sign extra Windows executables (the bundled Python)"
    )
    sign_windows.add_argument("files", nargs="+")
    sign_windows.set_defaults(run=command_sign_windows)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
