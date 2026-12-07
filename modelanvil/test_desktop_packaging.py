import importlib.util
import tempfile
from pathlib import Path

from django.test import SimpleTestCase

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "desktop"
    / "scripts"
    / "prepare_backend.py"
)
spec = importlib.util.spec_from_file_location("desktop_prepare_backend", SCRIPT)
prepare_backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_backend)

KEPT = [
    "pyarrow/libarrow.so.2600",
    "pyarrow/libarrow_python.so.2600",
    "pyarrow/lib.cpython-312-x86_64-linux-gnu.so",
    "pyarrow/_parquet.cpython-312-x86_64-linux-gnu.so",
    "pyarrow/parquet/core.py",
    "botocore/data/endpoints.json",
    "botocore/data/s3/2006-03-01/service-2.json.gz",
    "botocore/data/sts/2011-06-15/service-2.json.gz",
    "django/conf/locale/de/LC_MESSAGES/django.mo",
    "pip/__init__.py",
    "psycopg_binary/__init__.py",
]
REMOVED = [
    "pyarrow/libarrow_s3.so.2600",
    "pyarrow/_s3fs.cpython-312-x86_64-linux-gnu.so",
    "pyarrow/libarrow_flight.so.2600",
    "pyarrow/_pyarrow_cpp_tests.cpython-312-x86_64-linux-gnu.so",
    "pyarrow/libarrow_python.so",
    "pyarrow/libarrow_python.so.2600.0.0",
    "pyarrow/tests/test_table.py",
    "botocore/data/ec2/2016-11-15/service-2.json.gz",
    "django/conf/locale/de/LC_MESSAGES/django.po",
    "numpy/tests/test_numpy_version.py",
]


class PruneSitePackagesTests(SimpleTestCase):
    def make_site(self):
        site = Path(tempfile.mkdtemp())
        for name in KEPT + REMOVED:
            path = site / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * 10)
        return site

    def test_linux_prune_keeps_what_the_backend_loads(self):
        site = self.make_site()
        saved = prepare_backend.prune_site_packages(site, "linux")
        for name in KEPT:
            self.assertTrue((site / name).exists(), name)
        for name in REMOVED:
            self.assertFalse((site / name).exists(), name)
        self.assertEqual(saved, 10 * len(REMOVED))

    def test_other_platforms_keep_every_library_copy(self):
        site = self.make_site()
        prepare_backend.prune_site_packages(site, "darwin")
        self.assertTrue((site / "pyarrow/libarrow_python.so").exists())
        self.assertFalse((site / "pyarrow/libarrow_s3.so.2600").exists())
        self.assertFalse((site / "botocore/data/ec2").exists())
