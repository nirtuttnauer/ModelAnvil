"""docs/api.md lists every served route; keep it generated from the URL config."""

import sys
from pathlib import Path

from django.test import SimpleTestCase

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import api_routes  # noqa: E402


class ApiReferenceTests(SimpleTestCase):
    def test_route_index_is_current(self):
        current = api_routes.DOC.read_text()
        expected = api_routes.apply(current, api_routes.render(api_routes.collect_routes()))
        self.assertEqual(
            current, expected, "docs/api.md is out of date. Run: python scripts/api_routes.py"
        )

    def test_index_ignores_head_added_after_a_request(self):
        before = api_routes.render(api_routes.collect_routes())
        response = self.client.get("/api/v1/projects/")
        self.assertIn(response.status_code, {200, 401, 403})
        self.assertEqual(api_routes.render(api_routes.collect_routes()), before)

    def test_every_openapi_path_is_served(self):
        served = {api_routes._shape(path) for path, _, _ in api_routes.collect_routes()}
        missing = sorted(api_routes.documented_paths() - served)
        self.assertEqual(missing, [], "The OpenAPI document describes paths the server does not route")
