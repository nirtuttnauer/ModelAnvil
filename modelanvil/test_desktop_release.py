import importlib.util
import json
import tempfile
from pathlib import Path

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
        self.assertIsNone(release.version_from_tag("v1.4.0"))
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
