import importlib.util
import json
import tempfile
from pathlib import Path
from unittest import mock

from django.test import SimpleTestCase

SCRIPT = Path(__file__).resolve().parent.parent / "desktop" / "scripts" / "release.py"
spec = importlib.util.spec_from_file_location("desktop_release", SCRIPT)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)

KEYS = {
    "MODELANVIL_UPDATER_PUBKEY": "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk=",
    "TAURI_SIGNING_PRIVATE_KEY": "secret",
    "GITHUB_REPOSITORY": "owner/ModelAnvil",
}


class ReleaseConfigTests(SimpleTestCase):
    def test_tag_sets_the_version(self):
        self.assertEqual(release.version_from_tag("desktop-v1.4.0"), "1.4.0")
        self.assertEqual(
            release.version_from_tag("desktop-v2.0.0-beta.1"), "2.0.0-beta.1"
        )
        self.assertEqual(release.version_from_tag("v1.4.0"), "1.4.0")
        self.assertIsNone(release.version_from_tag("vnext"))
        # CI building a release from main passes the tag it just made.
        self.assertEqual(
            release.build_config(
                {"MODELANVIL_RELEASE_TAG": "v1.5.0", "GITHUB_REF_NAME": "main", "GITHUB_REF_TYPE": "branch"}
            ).get("version"),
            "1.5.0",
        )
        self.assertIsNone(release.version_from_tag("main"))
        overlay = release.build_config(
            {"GITHUB_REF_NAME": "desktop-v1.4.0", "GITHUB_REF_TYPE": "tag"}
        )
        self.assertEqual(overlay, {"version": "1.4.0"})

    def test_branch_builds_keep_the_configured_version(self):
        overlay = release.build_config(
            {"GITHUB_REF_NAME": "desktop-v1.4.0", "GITHUB_REF_TYPE": "branch"}
        )
        self.assertEqual(overlay, {})

    def test_no_signing_key_means_no_updater(self):
        self.assertEqual(
            release.build_config(
                {"GITHUB_REF_NAME": "42/merge", "GITHUB_REF_TYPE": "branch"}
            ),
            {},
        )

    def test_signing_key_turns_on_signed_updates(self):
        overlay = release.build_config(
            {**KEYS, "GITHUB_REF_NAME": "desktop-v1.0.0", "GITHUB_REF_TYPE": "tag"}
        )
        self.assertEqual(overlay["version"], "1.0.0")
        self.assertTrue(overlay["bundle"]["createUpdaterArtifacts"])
        updater = overlay["plugins"]["updater"]
        self.assertEqual(updater["pubkey"], KEYS["MODELANVIL_UPDATER_PUBKEY"])
        self.assertEqual(
            updater["endpoints"],
            [
                "https://github.com/owner/ModelAnvil/releases/latest/download/latest.json"
            ],
        )
        self.assertEqual(updater["windows"], {"installMode": "passive"})

    def test_endpoint_can_be_overridden_but_must_be_https(self):
        overlay = release.build_config(
            {
                **KEYS,
                "MODELANVIL_UPDATER_ENDPOINT": "https://updates.example.com/latest.json",
            }
        )
        self.assertEqual(
            overlay["plugins"]["updater"]["endpoints"],
            ["https://updates.example.com/latest.json"],
        )
        with self.assertRaisesMessage(release.ReleaseError, "https"):
            release.build_config(
                {
                    **KEYS,
                    "MODELANVIL_UPDATER_ENDPOINT": "http://updates.example.com/latest.json",
                }
            )

    def test_half_configured_signing_is_an_error(self):
        with self.assertRaisesMessage(
            release.ReleaseError, "MODELANVIL_UPDATER_PUBKEY"
        ):
            release.build_config({"TAURI_SIGNING_PRIVATE_KEY": "secret"})
        with self.assertRaisesMessage(
            release.ReleaseError, "TAURI_SIGNING_PRIVATE_KEY"
        ):
            release.build_config({"MODELANVIL_UPDATER_PUBKEY": "key"})


class CollectAndManifestTests(SimpleTestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.bundle = self.root / "bundle"
        files = {
            "dmg/ModelAnvil_1.0.0_aarch64.dmg": "dmg",
            "macos/ModelAnvil.app.tar.gz": "app",
            "macos/ModelAnvil.app.tar.gz.sig": "sig-app",
            "nsis/ModelAnvil_1.0.0_x64-setup.exe": "exe",
            "nsis/ModelAnvil_1.0.0_x64-setup.exe.sig": "sig-exe",
            "msi/ModelAnvil_1.0.0_x64_en-US.msi": "msi",
            "msi/ModelAnvil_1.0.0_x64_en-US.msi.sig": "sig-msi",
            "deb/ModelAnvil_1.0.0_amd64.deb": "deb",
            "rpm/ModelAnvil-1.0.0-1.x86_64.rpm": "rpm",
        }
        for name, content in files.items():
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

    def fake_signer(self, path):
        path.with_name(path.name + ".sig").write_text(f"sig-{path.suffix[1:]}")
        self.signed.append(path.name)

    def test_collect_names_and_signs_update_files(self):
        self.signed = []
        out = self.root / "dist"
        release.collect(
            self.bundle,
            out,
            "1.0.0",
            sign_updates=True,
            signer=self.fake_signer,
            arch="aarch64",
        )
        names = sorted(path.name for path in out.iterdir())
        self.assertIn("ModelAnvil_1.0.0_aarch64.app.tar.gz", names)
        self.assertIn("ModelAnvil_1.0.0_aarch64.app.tar.gz.sig", names)
        self.assertNotIn("ModelAnvil.app.tar.gz", names)
        # Tauri signs the app archive and Windows installers; deb and rpm are signed here.
        self.assertEqual(
            sorted(self.signed),
            ["ModelAnvil-1.0.0-1.x86_64.rpm", "ModelAnvil_1.0.0_amd64.deb"],
        )
        # The disk image is not an update file, so it is never signed.
        self.assertNotIn("ModelAnvil_1.0.0_aarch64.dmg.sig", names)

    def test_collect_without_a_key_copies_installers_only(self):
        self.signed = []
        out = self.root / "dist"
        release.collect(
            self.bundle,
            out,
            "1.0.0",
            sign_updates=False,
            signer=self.fake_signer,
            arch="aarch64",
        )
        self.assertEqual(self.signed, [])
        self.assertTrue((out / "ModelAnvil_1.0.0_amd64.deb").exists())

    def test_sign_windows_is_a_registered_command(self):
        # The desktop build action runs `release.py sign-windows <files>` to sign the bundled Python.
        with mock.patch.object(release, "windows_signing", return_value=None):
            self.assertEqual(release.main(["sign-windows", "python.exe", "pythonw.exe"]), 0)

    def test_manifest_lists_every_signed_platform(self):
        self.signed = []
        out = self.root / "dist"
        release.collect(
            self.bundle,
            out,
            "1.0.0",
            sign_updates=True,
            signer=self.fake_signer,
            arch="aarch64",
        )
        manifest = release.build_manifest(
            out,
            "1.0.0",
            "https://github.com/owner/ModelAnvil/releases/download/desktop-v1.0.0",
            notes="Faster",
        )
        platforms = manifest["platforms"]
        self.assertEqual(
            sorted(platforms),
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
        self.assertEqual(platforms["windows-x86_64"], platforms["windows-x86_64-nsis"])
        self.assertEqual(platforms["windows-x86_64-nsis"]["signature"], "sig-exe")
        self.assertEqual(
            platforms["linux-x86_64-rpm"]["url"],
            "https://github.com/owner/ModelAnvil/releases/download/desktop-v1.0.0/ModelAnvil-1.0.0-1.x86_64.rpm",
        )
        self.assertEqual(manifest["version"], "1.0.0")
        self.assertEqual(manifest["notes"], "Faster")
        json.dumps(manifest)

    def test_manifest_needs_signed_files(self):
        out = self.root / "unsigned"
        release.collect(self.bundle, out, "1.0.0", sign_updates=False)
        for signature in out.glob("*.sig"):
            signature.unlink()
        with self.assertRaises(release.ReleaseError):
            release.build_manifest(out, "1.0.0", "https://example.com")


AZURE = {
    "AZURE_SIGNING_ENDPOINT": "https://eus.codesigning.azure.net",
    "AZURE_SIGNING_ACCOUNT": "modelanvil",
    "AZURE_SIGNING_PROFILE": "public",
    "AZURE_CLIENT_ID": "id",
    "AZURE_CLIENT_SECRET": "secret",
    "AZURE_TENANT_ID": "tenant",
}


class WindowsSigningTests(SimpleTestCase):
    def test_unsigned_without_settings(self):
        self.assertIsNone(release.windows_signing({}))
        self.assertNotIn("bundle", release.build_config({}))

    def test_certificate_thumbprint(self):
        overlay = release.build_config({"WINDOWS_CERTIFICATE_THUMBPRINT": "ABC123"})
        self.assertEqual(
            overlay["bundle"]["windows"],
            {
                "certificateThumbprint": "ABC123",
                "digestAlgorithm": "sha256",
                "timestampUrl": "http://timestamp.digicert.com",
            },
        )

    def test_azure_artifact_signing_wins(self):
        overlay = release.build_config(
            {**AZURE, "WINDOWS_CERTIFICATE_THUMBPRINT": "ABC123"}
        )
        self.assertEqual(
            overlay["bundle"]["windows"],
            {
                "signCommand": "artifact-signing-cli -e https://eus.codesigning.azure.net "
                "-a modelanvil -c public -d ModelAnvil %1"
            },
        )

    def test_partial_azure_settings_are_an_error(self):
        settings = dict(AZURE)
        del settings["AZURE_SIGNING_PROFILE"]
        with self.assertRaisesMessage(release.ReleaseError, "AZURE_SIGNING_PROFILE"):
            release.build_config(settings)

    def test_signing_and_updates_share_the_bundle_block(self):
        overlay = release.build_config(
            {**KEYS, "WINDOWS_CERTIFICATE_THUMBPRINT": "ABC123"}
        )
        self.assertTrue(overlay["bundle"]["createUpdaterArtifacts"])
        self.assertEqual(
            overlay["bundle"]["windows"]["certificateThumbprint"], "ABC123"
        )


SIGN_SCRIPT = (
    Path(__file__).resolve().parent.parent / "desktop" / "scripts" / "sign_macos.py"
)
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
