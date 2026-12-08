# modelanvil-cli

`anvil` drives a ModelAnvil server from a terminal or an AI agent: upload examples, fine-tune small language models, read the training verdict, evaluate, chat, deploy and publish. Every command is one of the server's MCP tools, so the CLI and agents always offer the same actions.

```bash
pip install ./cli
anvil login                     # browser sign-in, or: anvil login --api-key mkv_...
anvil status
anvil start-fine-tune --dataset-revision 12 --wait
```

No dependencies beyond the Python standard library (3.9+). See [docs/claude.md](../docs/claude.md) for every command, Claude Code and Claude desktop setup, and the Claude skill.

Tests: `python -m unittest discover -s cli/tests` (offline). The end-to-end tests against a live server are in `modelanvil/agent_access/test_cli_end_to_end.py`.
