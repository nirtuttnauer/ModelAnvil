"""Rehearse a change of the update key with real builds of the app and test keys. macOS and Linux.

    python desktop/scripts/rehearse_key_change.py                 # macOS
    xvfb-run -a -s '-noreset' python desktop/scripts/rehearse_key_change.py     # Linux

Builds the app four times, publishes the builds on a server on this computer
with the same steps a release takes (release.py config and sign), and then
drives installed copies through every way across the change:

    1.0.0  old key, set up like the releases before keys had their own lists
    1.1.0  the bridge: signed with the old key, trusts the new one
    1.2.0  signed with the new key
    1.3.0  signed with the new key, and no longer knows the old one

Both keys are made here and thrown away. Everything happens in a temporary
folder with its own home folder, so an installed ModelAnvil is not touched.
Run it from the repository, with the Python that runs the backend. It needs
Rust; the first build takes a few minutes. Prints a table for desktop/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import release  # noqa: E402
import update_signature  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "desktop" / "src-tauri"
MAC = sys.platform == "darwin"
IDENTIFIER = "com.modelanvil.desktop"
OLD, BRIDGE, NEW, NEWER = "1.0.0", "1.1.0", "1.2.0", "1.3.0"
STEP_SECONDS = 180

# Stands in for the bundled Python: starts the backend that belongs to the app that is asking.
LAUNCHER = """#!{python}
import hashlib, json, os, subprocess, sys
parent = os.getppid()
if sys.platform == "darwin":
    program = subprocess.run(["ps", "-o", "comm=", "-p", str(parent)], capture_output=True, text=True).stdout.strip()
else:
    program = os.readlink(f"/proc/{{parent}}/exe")
with open(program, "rb") as handle:
    version = json.load(open({versions!r}))[hashlib.file_digest(handle, "sha256").hexdigest()]
root = os.path.join({backends!r}, version)
os.chdir(root)
os.environ["PYTHONPATH"] = root
os.execv({python!r}, [{python!r}, *sys.argv[1:]])
"""

# Each version leaves its mark in the database when it migrates, and can be told to fail right after.
AFTER_MIGRATION = """    desktop_updates.record_migrated(data_dir, version)
    from django.db import connection
    with connection.cursor() as cursor:
        cursor.execute('CREATE TABLE IF NOT EXISTS rehearsal (version TEXT UNIQUE)')
        cursor.execute('INSERT OR IGNORE INTO rehearsal VALUES (%s)', [version])
    if (ROOT / 'BROKEN').exists():
        raise SystemExit('This version is broken on purpose.')
"""


class Server(SimpleHTTPRequestHandler):
    """Answers like GitHub: /releases/download/<tag>/<file> and /releases/latest/download/<file>."""

    latest = ""

    def translate_path(self, path: str) -> str:
        return super().translate_path(path.replace("/releases/latest/download/", f"/releases/download/v{Server.latest}/"))

    def log_message(self, *arguments) -> None:
        pass


class Rehearsal:
    def __init__(self, work: Path):
        self.work = work
        self.releases = work / "site" / "releases" / "download"
        self.backends = work / "backends"
        self.releases.mkdir(parents=True)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Server, directory=str(work / "site")))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.site = f"http://127.0.0.1:{self.server.server_port}"
        private_old, self.old = update_signature.throwaway()
        private_new, self.new = update_signature.throwaway()
        self.private = {self.old: private_old, self.new: private_new}
        release.FIRST_KEY = self.old.name
        if not MAC:  # an unpackaged Linux build updates by replacing itself
            release.TARGETS += ((re.compile(r"_x64\.bin$"), ("linux-x86_64",)), (re.compile(r"_aarch64\.bin$"), ("linux-aarch64",)))
        self.versions: dict[str, str] = {}
        self.rows: list[tuple[str, str]] = []

    # ---- building and publishing ----

    def config(self, version: str, trusts, previous=None) -> dict:
        env = {
            "MODELANVIL_RELEASE_TAG": f"v{version}",
            "GITHUB_REPOSITORY": "rehearsal/app",
            "MODELANVIL_UPDATER_PUBKEY": trusts.encoded(),
            "MODELANVIL_UPDATER_PREVIOUS_PUBKEY": previous.encoded() if previous else "",
        }
        config = release.build_config(env)
        updater = config["plugins"]["updater"]
        updater["endpoints"] = [url.replace("https://github.com/rehearsal/app", self.site) for url in updater["endpoints"]]
        updater["dangerousInsecureTransportProtocol"] = True  # only this computer is asked
        if version == OLD:
            updater["endpoints"] = [f"{self.site}/releases/latest/download/latest.json"]
        return config

    def build(self, version: str, config: dict) -> Path:
        print(f"Building {version}", flush=True)
        # Without debug symbols the program is much smaller, and every update is copied and checked several times.
        env = {**os.environ, "TAURI_CONFIG": json.dumps(config), "CARGO_PROFILE_DEV_DEBUG": "0", "CARGO_PROFILE_DEV_STRIP": "symbols"}
        subprocess.run(["cargo", "build", "--locked", "--quiet"], cwd=CRATE, check=True, env=env)
        target = Path(os.environ.get("CARGO_TARGET_DIR", CRATE / "target")) / "debug" / "modelanvil-desktop"
        folder = self.work / "builds" / version
        folder.mkdir(parents=True)
        program = folder / "ModelAnvil"
        if MAC:
            contents = folder / "ModelAnvil.app" / "Contents"
            (contents / "MacOS").mkdir(parents=True)
            (contents / "Resources").mkdir()
            program = contents / "MacOS" / "ModelAnvil"
            (contents / "Info.plist").write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0"><dict>'
                f"<key>CFBundleExecutable</key><string>ModelAnvil</string><key>CFBundleIdentifier</key><string>{IDENTIFIER}</string>"
                f"<key>CFBundleName</key><string>ModelAnvil</string><key>CFBundlePackageType</key><string>APPL</string>"
                f"<key>CFBundleShortVersionString</key><string>{version}</string></dict></plist>\n"
            )
        shutil.copy2(target, program)
        if MAC:
            subprocess.run(["codesign", "--force", "--sign", "-", str(folder / "ModelAnvil.app")], check=True, capture_output=True)
        with program.open("rb") as handle:
            self.versions[hashlib.file_digest(handle, "sha256").hexdigest()] = version
        return folder

    def publish(self, version: str, built: Path, signer, trusts, previous: str | None) -> None:
        folder = self.releases / f"v{version}"
        folder.mkdir()
        arch = release.mac_arch()
        if MAC:
            release.pack_app(built / "ModelAnvil.app", folder / f"ModelAnvil_{version}_{arch}.app.tar.gz")
        else:
            shutil.copy2(built / "ModelAnvil", folder / f"ModelAnvil_{version}_{arch}.bin")
        key = update_signature.read_private(self.private[signer])
        release.sign_release(folder, self.releases / f"v{previous}" if previous else None, version,
                             f"{self.site}/releases/download/v{version}", key, app_key=trusts.name)
        if version == OLD:
            (folder / release.manifest_name(signer.name)).unlink()

    def backend(self, version: str) -> None:
        folder = self.backends / version
        folder.mkdir(parents=True)
        for name in ("modelanvil", "catalog", "contracts", "playbooks", "plugins", "scripts"):
            shutil.copytree(ROOT / name, folder / name, ignore=shutil.ignore_patterns("__pycache__", "test_*.py"))
        (folder / "VERSION").write_text(version + "\n")
        (folder / "web" / "dist").mkdir(parents=True)
        (folder / "web" / "dist" / "index.html").write_text('<div id="root"></div>')
        source = folder / "modelanvil" / "desktop.py"
        text = source.read_text(encoding="utf-8")
        line = "    desktop_updates.record_migrated(data_dir, version)\n"
        assert text.count(line) == 1, "modelanvil/desktop.py changed; update this rehearsal"
        source.write_text(text.replace(line, AFTER_MIGRATION), encoding="utf-8")

    def prepare(self) -> None:
        plan = (
            (OLD, self.old, self.old, None, None),
            (BRIDGE, self.old, self.new, self.old, OLD),
            (NEW, self.new, self.new, self.old, BRIDGE),
            (NEWER, self.new, self.new, None, NEW),
        )
        for version, signer, trusts, keeps, previous in plan:
            built = self.build(version, self.config(version, trusts, keeps))
            self.publish(version, built, signer, trusts, previous)
            self.backend(version)
        (self.work / "versions.json").write_text(json.dumps(self.versions))
        launcher = self.work / "python"
        launcher.write_text(LAUNCHER.format(python=sys.executable, versions=str(self.work / "versions.json"), backends=str(self.backends)))
        launcher.chmod(0o755)

    # ---- driving an installed app ----

    def install(self, name: str, version: str, latest: str, broken: tuple[str, ...] = ()) -> Installed:
        Server.latest = latest
        for each in (OLD, BRIDGE, NEW, NEWER):
            (self.backends / each / "BROKEN").unlink(missing_ok=True)
        for each in broken:
            (self.backends / each / "BROKEN").touch()
        return Installed(self, self.work / "computers" / name, version)

    def passed(self, name: str, result: str) -> None:
        self.rows.append((name, result))
        print(f"PASS  {name}: {result}", flush=True)


class Installed:
    """One computer with ModelAnvil on it."""

    def __init__(self, rehearsal: Rehearsal, home: Path, version: str):
        self.rehearsal, self.home = rehearsal, home
        shutil.copytree(rehearsal.work / "builds" / version, home / "Applications")
        base = home / "Library" / "Application Support" if MAC else home / ".local" / "share"
        self.data = base / IDENTIFIER
        inside = "ModelAnvil.app/Contents/MacOS/ModelAnvil" if MAC else "ModelAnvil"
        self.program = home / "Applications" / inside

    def __enter__(self) -> Installed:
        self.open()
        return self

    def __exit__(self, kind, *_) -> None:
        if kind:
            for log in self.home.rglob("*.log"):
                print(f"--- {log}\n{log.read_text(errors='replace')[-3000:]}", file=sys.stderr)
            print("state:", self.read("state.json"), "outcome:", self.read("outcome.json"), file=sys.stderr)
        self.close()

    def open(self) -> None:
        env = {name: value for name, value in os.environ.items() if not name.startswith(("XDG_", "MODELANVIL_", "DJANGO_"))}
        env |= {
            "HOME": str(self.home),
            "MODELANVIL_DESKTOP_PYTHON": str(self.rehearsal.work / "python"),
            "MODELANVIL_DESKTOP_APP": str(self.rehearsal.backends),
            "MODELANVIL_DESKTOP_TRAINING_DEVICE": "off",
            "NO_PROXY": "127.0.0.1",
            "no_proxy": "127.0.0.1",
        }
        with (self.home / "shell.log").open("ab") as log:
            subprocess.Popen([str(self.program)], env=env, stdout=log, stderr=log, start_new_session=True)

    def processes(self) -> list[int]:
        """This computer's app: after an update it is a new process, so look for the program itself."""
        listing = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True).stdout
        found = (line.strip().split(None, 1) for line in listing.splitlines())
        return [int(parts[0]) for parts in found if len(parts) == 2 and parts[1].startswith(str(self.program))]

    def close(self) -> None:
        for pid in self.processes():
            os.kill(pid, signal.SIGTERM)
        self.until("the app to close", lambda: not self.processes())

    def read(self, name: str) -> dict:
        try:
            return json.loads((self.data / "updates" / name).read_text())
        except (OSError, ValueError):
            return {}

    def until(self, what: str, check):
        deadline = time.monotonic() + STEP_SECONDS
        while time.monotonic() < deadline:
            value = check()
            if value:
                return value
            time.sleep(0.5)
        raise AssertionError(f"Waited {STEP_SECONDS} seconds for {what}.")

    def ask(self, action: str) -> None:
        path = self.data / "updates" / "request.json"
        path.write_text(json.dumps({"action": action, "at": int(time.time())}))
        self.until("the app to take the request", lambda: not path.exists())

    def running(self, version: str, trusts) -> None:
        def ready():
            state = self.read("state.json")
            if state.get("current") != version or state.get("state") != "idle" or self.read("pending.json"):
                return False
            logs = [path for path in self.home.rglob("backend.log") if IDENTIFIER in str(path)]
            return any("[desktop] backend ready" in path.read_text(errors="replace") for path in logs)
        self.until(f"{version} to run", ready)
        shown = update_signature.read_public(self.read("state.json")["public_key"])
        assert shown == trusts, f"{version} trusts {shown.name}"

    def migrated(self) -> list[str]:
        with sqlite3.connect(self.data / "modelanvil.db") as database:
            return [row[0] for row in database.execute("SELECT version FROM rehearsal ORDER BY version")]

    def update(self, expected: str | None) -> None:
        """Look for an update, and install it when one was expected."""
        before = self.read("state.json").get("checked_at", 0)
        self.ask("check")

        def answered():
            state = self.read("state.json")
            assert state.get("state") != "error", state.get("error")
            return state if state.get("state") == "ready" or (state.get("state") == "idle" and state.get("checked_at", 0) > before) else None
        state = self.until("the answer about updates", answered)
        assert state.get("version") == expected, f"offered {state.get('version')}, expected {expected}"
        if expected:
            self.ask("install")

    def outcome(self, result: str, **values: str) -> dict:
        found = self.until(f"the outcome {result}", lambda: self.read("outcome.json") if self.read("outcome.json").get("result") else None)
        assert found["result"] == result, found
        for name, value in values.items():
            assert found[name] == value, found
        (self.data / "updates" / "outcome.json").unlink()
        return found


def scenarios(r: Rehearsal) -> None:
    with r.install("follows-every-release", OLD, BRIDGE) as app:
        app.running(OLD, r.old)
        app.update(BRIDGE)
        app.outcome("updated", version=BRIDGE)
        app.running(BRIDGE, r.new)
        r.passed(f"{OLD} to the bridge {BRIDGE}", f"updated; the app now trusts {r.new.name} instead of {r.old.name}")
        Server.latest = NEW
        time.sleep(1)  # the time of a check is kept in whole seconds
        app.update(NEW)
        app.outcome("updated", version=NEW)
        app.running(NEW, r.new)
        assert app.migrated() == [OLD, BRIDGE, NEW]
        r.passed(f"{BRIDGE} to {NEW}, the first one signed with the new key", "updated; the data came along")

    with r.install("was-away", OLD, NEWER) as app:
        app.running(OLD, r.old)
        app.update(BRIDGE)
        app.outcome("updated", version=BRIDGE)
        app.running(BRIDGE, r.new)
        time.sleep(1)
        app.update(NEWER)
        app.outcome("updated", version=NEWER)
        r.passed(f"{OLD}, opened only after {NEWER} was out", f"was offered the bridge {BRIDGE} first, then {NEWER}")

    with r.install("bridge-breaks", OLD, BRIDGE, broken=(BRIDGE,)) as app:
        app.running(OLD, r.old)
        app.update(BRIDGE)
        app.outcome("rolled_back", version=OLD, failed_version=BRIDGE)
        app.running(OLD, r.old)
        assert app.migrated() == [OLD]
        time.sleep(1)
        app.update(None)
        r.passed(f"the bridge {BRIDGE} fails its first start", f"went back to {OLD} with the earlier database; {BRIDGE} is not offered again")

    with r.install("first-new-release-breaks", BRIDGE, NEW, broken=(NEW,)) as app:
        app.running(BRIDGE, r.new)
        app.update(NEW)
        app.outcome("rolled_back", version=BRIDGE, failed_version=NEW)
        app.running(BRIDGE, r.new)
        assert app.migrated() == [BRIDGE]
        r.passed(f"{NEW} fails its first start", f"went back to the bridge {BRIDGE}, which is signed with the old key")

    with r.install("old-key-forgotten", BRIDGE, NEWER, broken=(NEWER,)) as app:
        app.running(BRIDGE, r.new)
        app.update(NEWER)
        found = app.outcome("rollback_failed", failed_version=NEWER)
        assert "older key" in found["reason"], found
        assert app.migrated() == [BRIDGE]
        app.close()
        # The person opens it again after the cause is gone: the app is still usable.
        (r.backends / NEWER / "BROKEN").unlink()
        app.open()
        app.running(NEWER, r.new)
        assert app.migrated() == [BRIDGE, NEWER]
        r.passed(f"{NEWER}, which does not know the old key, fails its first start",
                 f"said that {BRIDGE} has to be installed by hand, and put the earlier database back; opening it again worked")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", type=Path, help="work in this empty folder and leave it there")
    args = parser.parse_args()
    work = args.keep or Path(tempfile.mkdtemp(prefix="modelanvil-key-change-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        rehearsal = Rehearsal(work.resolve())
        print(f"Old key {rehearsal.old.name}, new key {rehearsal.new.name}")
        rehearsal.prepare()
        scenarios(rehearsal)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    system = f"macOS {platform.mac_ver()[0]}" if MAC else "Linux"
    print(f"\nEvery step worked on {system} ({platform.machine()}), {time.strftime('%Y-%m-%d', time.gmtime())}.\n")
    print("| What happens | Result |\n| --- | --- |")
    for row in rehearsal.rows:
        print("| {} | {} |".format(*row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
