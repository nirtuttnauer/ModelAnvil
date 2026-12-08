"""Write the MCP tool catalog the `anvil` CLI ships with (cli/src/modelanvil_cli/tools.json)."""
import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from modelanvil.agent_access.tools import TOOLS

SNAPSHOT = Path(settings.BASE_DIR) / "cli" / "src" / "modelanvil_cli" / "tools.json"


def snapshot_text() -> str:
    tools = [{**item.definition(), "scope": item.scope} for item in TOOLS]
    return json.dumps({"tools": tools}, indent=1, sort_keys=True) + "\n"


class Command(BaseCommand):
    help = "Regenerate the CLI's bundled copy of the MCP tool list."

    def add_arguments(self, parser):
        parser.add_argument("--check", action="store_true", help="Exit 1 if the snapshot is out of date instead of writing it.")

    def handle(self, *args, check=False, **options):
        text = snapshot_text()
        current = SNAPSHOT.read_text(encoding="utf-8") if SNAPSHOT.exists() else ""
        if check:
            if current != text:
                raise CommandError("cli/src/modelanvil_cli/tools.json is out of date. Run: python manage.py export_mcp_tools")
            return
        SNAPSHOT.write_text(text, encoding="utf-8")
        self.stdout.write(f"Wrote {len(TOOLS)} tools to {SNAPSHOT}")
