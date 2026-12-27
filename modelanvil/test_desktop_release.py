import base64
import importlib.util
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import yaml
from django.test import SimpleTestCase

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "desktop" / "scripts" / "release.py"
spec = importlib.util.spec_from_file_location("desktop_release", SCRIPT)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)

signature = release.update_signature

# The public key of the first releases, as installed apps carry it.
FIRST_PUBKEY = (
    "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDM2NDlCREJGMzVERjVGOUUKUldTZVg5ODF2NzFKTnFEUFR2VGg2Rno2"
    "Q2hlREtCMTNhUHN6akJsOVhLNnpLS1lZaDBoMHJ4SjEK"
)
BUILD = {"MODELANVIL_UPDATER_PUBKEY": FIRST_PUBKEY, "GITHUB_REPOSITORY": "owner/ModelAnvil"}
FIRST_KEY = release.FIRST_KEY


def temporary(test):
    folder = Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, folder, ignore_errors=True)
    return folder


class ReleaseConfigTests(SimpleTestCase):
    def test_tag_sets_the_version(self):
        self.assertEqual(release.version_from_tag("desktop-v1.4.0"), "1.4.0")
        self.assertEqual(release.version_from_tag("desktop-v2.0.0-beta.1"), "2.0.0-beta.1")
        self.assertEqual(release.version_from_tag("v1.4.0"), "1.4.0")
        self.assertIsNone(release.version_from_tag("vnext"))
        self.assertIsNone(release.version_from_tag("main"))
        overlay = release.build_config(
            {"MODELANVIL_RELEASE_TAG": "v1.5.0", "GITHUB_REF_NAME": "main", "GITHUB_REF_TYPE": "branch"}
        )
        self.assertEqual(overlay, {"version": "1.5.0"})

    def test_branch_builds_keep_the_configured_version(self):
        self.assertEqual(release.build_config({"GITHUB_REF_NAME": "desktop-v1.4.0", "GITHUB_REF_TYPE": "branch"}), {})

    def test_the_app_gets_the_public_key_and_its_own_update_list(self):
        overlay = release.build_config({**BUILD, "MODELANVIL_RELEASE_TAG": "v1.0.0"})
        self.assertEqual(overlay["version"], "1.0.0")
        self.assertNotIn("bundle", overlay)  # nothing is signed in a build
        self.assertEqual(
            overlay["plugins"],
            {
                "updater": {
                    "pubkey": FIRST_PUBKEY,
                    "endpoints": [
                        f"https://github.com/owner/ModelAnvil/releases/latest/download/latest-{release.FIRST_KEY}.json"
                    ],
                    "requireSignedVersion": True,
                    "windows": {"installMode": "passive"},
                }
            },
        )

    def test_the_key_before_this_one_is_kept_for_going_back(self):
        new = signature.PublicKey(b"12345678", bytes(32)).encoded()
        overlay = release.build_config(
            {**BUILD, "MODELANVIL_UPDATER_PUBKEY": new, "MODELANVIL_UPDATER_PREVIOUS_PUBKEY": FIRST_PUBKEY}
        )
        self.assertEqual(overlay["plugins"]["modelanvil"], {"previousPubkeys": [FIRST_PUBKEY]})
        same = release.build_config({**BUILD, "MODELANVIL_UPDATER_PREVIOUS_PUBKEY": FIRST_PUBKEY})
        self.assertNotIn("modelanvil", same["plugins"])

    def test_a_private_key_in_a_build_is_an_error(self):
        with self.assertRaisesMessage(release.ReleaseError, "only in the signing job"):
            release.build_config({**BUILD, "TAURI_SIGNING_PRIVATE_KEY": "secret"})

    def test_a_broken_public_key_is_an_error(self):
        with self.assertRaisesMessage(release.ReleaseError, "MODELANVIL_UPDATER_PUBKEY"):
            release.build_config({**BUILD, "MODELANVIL_UPDATER_PUBKEY": "not a key"})

    def test_endpoint_can_be_overridden_but_must_be_https(self):
        address = "https://updates.example.com/latest.json"
        overlay = release.build_config({**BUILD, "MODELANVIL_UPDATER_ENDPOINT": address})
        self.assertEqual(overlay["plugins"]["updater"]["endpoints"], [address])
        with self.assertRaisesMessage(release.ReleaseError, "https"):
            release.build_config({**BUILD, "MODELANVIL_UPDATER_ENDPOINT": address.replace("https", "http")})


class CollectTests(SimpleTestCase):
    def test_collect_packs_the_app_and_copies_the_installers(self):
        root = temporary(self)
        files = (
            "dmg/ModelAnvil_1.0.0_aarch64.dmg",
            "macos/ModelAnvil.app/Contents/MacOS/modelanvil-desktop",
            "nsis/ModelAnvil_1.0.0_x64-setup.exe",
            "msi/ModelAnvil_1.0.0_x64_en-US.msi",
            "deb/ModelAnvil_1.0.0_amd64.deb",
            "rpm/ModelAnvil-1.0.0-1.x86_64.rpm",
        )
        for name in files:
            (root / "bundle" / name).parent.mkdir(parents=True, exist_ok=True)
            (root / "bundle" / name).write_text(name)
        release.collect(root / "bundle", root / "dist", "1.0.0", arch="aarch64")
        self.assertEqual(
            sorted(path.name for path in (root / "dist").iterdir()),
            [
                "ModelAnvil-1.0.0-1.x86_64.rpm",
                "ModelAnvil_1.0.0_aarch64.app.tar.gz",
                "ModelAnvil_1.0.0_aarch64.dmg",
                "ModelAnvil_1.0.0_amd64.deb",
                "ModelAnvil_1.0.0_x64-setup.exe",
                "ModelAnvil_1.0.0_x64_en-US.msi",
            ],
        )
        with tarfile.open(root / "dist" / "ModelAnvil_1.0.0_aarch64.app.tar.gz") as archive:
            self.assertIn("ModelAnvil.app/Contents/MacOS/modelanvil-desktop", archive.getnames())


class SealTests(SimpleTestCase):
    """The signing jobs refuse anything that is not exactly what the build made."""

    def setUp(self):
        self.folder = temporary(self)
        (self.folder / "a.deb").write_bytes(b"package a")
        (self.folder / "b.rpm").write_bytes(b"package b")
        self.digest = release.seal(self.folder)

    def refuse(self, message, digest=None):
        with self.assertRaisesMessage(release.ReleaseError, message):
            release.check(self.folder, self.digest if digest is None else digest)

    def test_unchanged_packages_pass(self):
        self.assertEqual([path.name for path in release.check(self.folder, self.digest)], ["a.deb", "b.rpm"])

    def test_a_changed_package_is_refused(self):
        (self.folder / "a.deb").write_bytes(b"package A")
        self.refuse("changed after the build: a.deb")

    def test_a_changed_package_with_a_new_list_of_hashes_is_refused(self):
        (self.folder / "a.deb").write_bytes(b"package A")
        release.seal(self.folder)
        self.refuse("not the one the build made")

    def test_added_and_missing_packages_are_refused(self):
        (self.folder / "c.msi").write_bytes(b"extra")
        self.refuse("added or removed after the build: c.msi")
        (self.folder / "c.msi").unlink()
        (self.folder / "b.rpm").unlink()
        self.refuse("added or removed after the build: b.rpm")

    def test_a_missing_digest_is_refused(self):
        self.refuse("not the one the build made", digest="")

    def test_the_command_fails(self):
        (self.folder / "a.deb").write_bytes(b"package A")
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            self.assertEqual(release.main(["check", "--digest", self.digest, str(self.folder)]), 1)


def new_key():
    private, _ = signature.throwaway()
    return signature.read_private(private)


class SignReleaseTests(SimpleTestCase):
    BASE = "https://github.com/owner/ModelAnvil/releases/download/v"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.old, cls.new = new_key(), new_key()

    def setUp(self):
        self.root = temporary(self)
        # The rehearsal's old key stands in for the first real one.
        patch = mock.patch.object(release, "FIRST_KEY", self.old.public.name)
        patch.start()
        self.addCleanup(patch.stop)

    def release(self, version, key, app_key, previous=None):
        folder = self.root / version
        folder.mkdir()
        for name in (
            f"ModelAnvil_{version}_aarch64.app.tar.gz",
            f"ModelAnvil_{version}_aarch64.dmg",
            f"ModelAnvil_{version}_x64-setup.exe",
            f"ModelAnvil_{version}_x64_en-US.msi",
            f"ModelAnvil_{version}_amd64.deb",
            f"ModelAnvil-{version}-1.x86_64.rpm",
        ):
            (folder / name).write_text(name)
        release.sign_release(folder, previous, version, self.BASE + version, key, "Faster", (), app_key.public.name)
        return folder

    def lists(self, folder):
        return {path.name: json.loads(path.read_text())["version"] for path in folder.glob("latest*.json")}

    def test_every_platform_is_listed_with_a_signature_the_app_accepts(self):
        folder = self.release("1.0.0", self.old, self.old)
        manifest = json.loads((folder / "latest.json").read_text())
        self.assertEqual(
            sorted(manifest["platforms"]),
            [
                "darwin-aarch64",
                "darwin-aarch64-app",
                "linux-x86_64-deb",
                "linux-x86_64-rpm",
                "windows-x86_64",
                "windows-x86_64-msi",
                "windows-x86_64-nsis",
            ],
        )
        self.assertEqual((manifest["version"], manifest["notes"]), ("1.0.0", "Faster"))
        self.assertFalse((folder / "ModelAnvil_1.0.0_aarch64.dmg.sig").exists())  # not an update file
        deb = folder / "ModelAnvil_1.0.0_amd64.deb"
        entry = manifest["platforms"]["linux-x86_64-deb"]
        self.assertEqual(entry["url"], self.BASE + "1.0.0/ModelAnvil_1.0.0_amd64.deb")
        self.assertEqual(entry["signature"], (folder / (deb.name + ".sig")).read_text().strip())
        signature.verify_file(deb, self.old.public, "1.0.0")
        for key, version in ((self.new.public, "1.0.0"), (self.old.public, "1.0.1")):
            with self.assertRaises(signature.SignatureError):
                signature.verify_file(deb, key, version)
        deb.write_text("changed")
        with self.assertRaises(signature.SignatureError):
            signature.verify_file(deb, self.old.public, "1.0.0")

    def test_changing_the_key_strands_nobody(self):
        old, new = (f"latest-{key.public.name}.json" for key in (self.old, self.new))
        first = self.release("1.0.0", self.old, self.old)
        self.assertEqual(self.lists(first), {"latest.json": "1.0.0", old: "1.0.0"})
        bridge = self.release("1.1.0", self.old, self.new, first)
        self.assertEqual(self.lists(bridge), {"latest.json": "1.1.0", old: "1.1.0", new: "1.1.0"})
        # From here on the old lists stay on the bridge, for people who were away.
        after = self.release("1.2.0", self.new, self.new, bridge)
        self.assertEqual(self.lists(after), {"latest.json": "1.1.0", old: "1.1.0", new: "1.2.0"})
        later = self.release("1.3.0", self.new, self.new, after)
        self.assertEqual(self.lists(later), {"latest.json": "1.1.0", old: "1.1.0", new: "1.3.0"})

    def test_a_new_key_without_the_last_lists_is_refused(self):
        with self.assertRaisesMessage(release.ReleaseError, "latest.json is missing"):
            self.release("1.2.0", self.new, self.new)

    def test_a_missing_platform_is_refused(self):
        folder = self.root / "partial"
        folder.mkdir()
        (folder / "ModelAnvil_1.0.0_amd64.deb").write_text("deb")
        with self.assertRaisesMessage(release.ReleaseError, "windows-x86_64-nsis"):
            release.sign_release(folder, None, "1.0.0", self.BASE, self.old, require=("windows-x86_64-nsis",))

    def test_the_private_key_must_belong_to_the_configured_public_one(self):
        private, public = signature.throwaway()
        env = {"TAURI_SIGNING_PRIVATE_KEY": private, "MODELANVIL_UPDATER_PUBKEY": public.encoded()}
        self.assertEqual(release.signing_key(env).public, public)
        env["MODELANVIL_UPDATER_PUBKEY"] = self.new.public.encoded()
        with self.assertRaisesMessage(release.ReleaseError, "Changing the update key"):
            release.signing_key(env)
        env["MODELANVIL_UPDATER_PREVIOUS_PUBKEY"] = public.encoded()
        with redirect_stdout(io.StringIO()):  # a bridge release
            self.assertEqual(release.signing_key(env).public, public)

    def test_the_first_key_is_the_one_in_the_docs(self):
        key = signature.read_public(FIRST_PUBKEY)
        self.assertEqual(FIRST_KEY, key.name)
        self.assertEqual(base64.b64decode(key.encoded()), base64.b64decode(FIRST_PUBKEY))


AZURE = {
    "AZURE_SIGNING_ENDPOINT": "https://eus.codesigning.azure.net",
    "AZURE_SIGNING_ACCOUNT": "modelanvil",
    "AZURE_SIGNING_PROFILE": "public",
    "AZURE_CLIENT_ID": "id",
    "AZURE_CLIENT_SECRET": "secret",
    "AZURE_TENANT_ID": "tenant",
}


class OpensslTests(SimpleTestCase):
    def choose(self, versions):
        ran = []

        def run(command, **options):
            if command[1:] == ['version']:
                return subprocess.CompletedProcess(command, 0, versions[command[0]], '')
            ran.append(command[0])
            return subprocess.CompletedProcess(command, 0, b'', b'')

        with (mock.patch.object(signature.shutil, 'which', side_effect=lambda name: name if name in versions else None),
              mock.patch.object(signature.subprocess, 'run', side_effect=run)):
            signature._openssl('pkey')
        return ran

    def test_takes_the_first_openssl_that_knows_ed25519(self):
        first, second = signature.OPENSSL[:2]
        for version in ('OpenSSL 3.5.4 30 Sep 2025', 'OpenSSL 4.0.0 14 Apr 2026'):
            self.assertEqual(self.choose({first: version}), [first])
        for version in ('LibreSSL 3.3.6', 'OpenSSL 1.1.1w  11 Sep 2023', ''):
            self.assertEqual(self.choose({first: version, second: 'OpenSSL 3.5.4 30 Sep 2025'}), [second])

    def test_says_what_it_found_when_none_will_do(self):
        with self.assertRaisesMessage(signature.SignatureError, 'LibreSSL 3.3.6'):
            self.choose({signature.OPENSSL[0]: 'LibreSSL 3.3.6'})


class WindowsSigningTests(SimpleTestCase):
    def test_unsigned_without_settings(self):
        self.assertIsNone(release.windows_signing({}))
        with redirect_stderr(io.StringIO()), mock.patch.dict("os.environ", clear=True):
            self.assertEqual(release.main(["sign-windows", "setup.exe"]), 1)

    def test_certificate_thumbprint(self):
        overlay = release.windows_signing({"WINDOWS_CERTIFICATE_THUMBPRINT": "ABC123"})
        self.assertEqual(
            overlay,
            {
                "certificateThumbprint": "ABC123",
                "digestAlgorithm": "sha256",
                "timestampUrl": "http://timestamp.digicert.com",
            },
        )

    def test_azure_artifact_signing_wins(self):
        overlay = release.windows_signing(
            {**AZURE, "WINDOWS_CERTIFICATE_THUMBPRINT": "ABC123"}
        )
        self.assertEqual(
            overlay,
            {
                "signCommand": "artifact-signing-cli -e https://eus.codesigning.azure.net "
                "-a modelanvil -c public -d ModelAnvil %1"
            },
        )

    def test_partial_azure_settings_are_an_error(self):
        settings = dict(AZURE)
        del settings["AZURE_SIGNING_PROFILE"]
        with self.assertRaisesMessage(release.ReleaseError, "AZURE_SIGNING_PROFILE"):
            release.windows_signing(settings)

    def test_installers_are_signed_with_the_certificate(self):
        env = {"WINDOWS_CERTIFICATE_THUMBPRINT": "ABC123"}
        with mock.patch.dict("os.environ", env, clear=True), mock.patch.object(release.subprocess, "run") as run:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(release.main(["sign-windows", "a.exe", "b.msi"]), 0)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual([(command[0], command[-1]) for command in commands], [("signtool", "a.exe"), ("signtool", "b.msi")])


WORKFLOW = ROOT / ".github" / "workflows" / "desktop.yml"
ACTION = ROOT / ".github" / "actions" / "desktop-build" / "action.yml"
SIGNING_JOBS = {"sign-macos", "sign-windows", "sign-updates"}


class ReleaseWorkflowTests(SimpleTestCase):
    """Who gets a secret, who may write, and in what order."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.workflow = yaml.safe_load(WORKFLOW.read_text())
        cls.jobs = cls.workflow["jobs"]

    def test_only_a_version_change_on_main_or_a_person_starts_it(self):
        triggers = self.workflow[True]  # YAML reads the key `on` as true
        self.assertEqual(triggers, {"push": {"branches": ["main"], "paths": ["VERSION"]}, "workflow_dispatch": None})

    def test_every_job_waits_for_the_plan(self):
        for name, job in self.jobs.items():
            if name != "plan":
                self.assertIn("plan", [job["needs"]] if isinstance(job["needs"], str) else job["needs"], name)

    def test_builds_get_no_secret(self):
        self.assertNotIn("secrets.", ACTION.read_text())
        for name, job in self.jobs.items():
            if name not in SIGNING_JOBS | {"publish"}:
                self.assertNotIn("secrets.", json.dumps(job), name)
                self.assertNotIn("environment", job, name)

    def test_signing_waits_for_approval_and_installs_nothing(self):
        for name in SIGNING_JOBS:
            job = self.jobs[name]
            self.assertEqual(job["environment"], "release", name)
            self.assertNotIn("permissions", job, name)
            text = json.dumps(job)
            for word in ("desktop-build", "actions/cache", "setup-", "npm ", "npx ", "pip install", "cargo "):
                self.assertNotIn(word, text, name)

    def test_signing_checks_the_packages_before_it_touches_a_secret(self):
        for name in SIGNING_JOBS:
            steps = [json.dumps(step) for step in self.jobs[name]["steps"]]
            check = next(i for i, step in enumerate(steps) if "release.py check --digest" in step)
            self.assertLess(check, next(i for i, step in enumerate(steps) if "secrets." in step), name)

    def test_only_publishing_can_write(self):
        self.assertEqual(self.workflow["permissions"], {"contents": "read"})
        writers = [name for name, job in self.jobs.items() if "write" in job.get("permissions", {}).values()]
        self.assertEqual(writers, ["publish"])
        self.assertIn("release.py check --digest", json.dumps(self.jobs["publish"]))

    def test_actions_are_pinned_and_checkouts_keep_no_token(self):
        for path in (WORKFLOW, ACTION):
            for use in re.findall(r"uses: (\S+)", path.read_text()):
                self.assertRegex(use, r"^(\./|[\w./-]+@[0-9a-f]{40}$)")
        for name, job in self.jobs.items():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout@"):
                    self.assertIs(step["with"]["persist-credentials"], False, name)


SIGN_SCRIPT = ROOT / "desktop" / "scripts" / "sign_macos.py"
sign_spec = importlib.util.spec_from_file_location("desktop_sign_macos", SIGN_SCRIPT)
sign_macos = importlib.util.module_from_spec(sign_spec)
sign_spec.loader.exec_module(sign_macos)


class MacSigningTests(SimpleTestCase):
    def test_finds_mach_o_files_only(self):
        root = Path(tempfile.mkdtemp())
        files = {
            "python/bin/python3.12": b"\xcf\xfa\xed\xfe" + b"\0" * 8,
            "python/lib/libpython3.12.dylib": b"\xcf\xfa\xed\xfe" + b"\0" * 8,
            "site/numpy/_core/_multiarray.so": b"\xca\xfe\xba\xbe\0\0\0\x02"
            + b"\0" * 8,
            "site/jars/Example.class": b"\xca\xfe\xba\xbe\0\0\0\x41" + b"\0" * 8,
            "site/module.py": b"print('hi')\n",
            "site/data.bin": b"\0\0",
        }
        for name, content in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        found = [
            path.relative_to(root).as_posix() for path in sign_macos.find_code(root)
        ]
        self.assertEqual(
            found,
            [
                "python/bin/python3.12",
                "python/lib/libpython3.12.dylib",
                "site/numpy/_core/_multiarray.so",
            ],
        )

    def test_interpreter_gets_entitlements_and_libraries_do_not(self):
        interpreter = sign_macos.codesign_command(
            Path("/b/python/bin/python3.12"), "Developer ID Application: X (T)"
        )
        library = sign_macos.codesign_command(
            Path("/b/python/lib/libpython3.12.dylib"), "Developer ID Application: X (T)"
        )
        for command in (interpreter, library):
            self.assertIn("--timestamp", command)
            self.assertEqual(command[command.index("--options") + 1], "runtime")
        self.assertIn("--entitlements", interpreter)
        self.assertNotIn("--entitlements", library)
        self.assertTrue(sign_macos.ENTITLEMENTS.exists())

    def test_only_a_busy_disk_image_is_tried_again(self):
        busy = subprocess.CompletedProcess([], 1, '', 'hdiutil: create failed - Resource busy')
        broken = subprocess.CompletedProcess([], 1, '', 'hdiutil: create failed - No space left on device')
        done = subprocess.CompletedProcess([], 0, '', '')
        image = Path('ModelAnvil.dmg')
        for results, runs, fails in (([busy, done], 2, False), ([broken], 1, True), ([busy] * 3, 3, True)):
            with (
                self.subTest(runs=runs, fails=fails),
                mock.patch.object(sign_macos.subprocess, 'run', side_effect=results) as run,
                mock.patch.object(sign_macos.time, 'sleep'),
            ):
                if fails:
                    with self.assertRaises(sign_macos.release.ReleaseError):
                        sign_macos.write_disk_image('ModelAnvil', Path('stage'), image)
                else:
                    sign_macos.write_disk_image('ModelAnvil', Path('stage'), image)
                self.assertEqual(run.call_count, runs)
