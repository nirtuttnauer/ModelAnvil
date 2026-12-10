# Use ModelAnvil from Claude

Claude can run the whole small-model loop in ModelAnvil: upload examples, fine-tune, read the training verdict, evaluate, compare, chat, deploy and publish. There are two ways in, and they offer the same actions:

- **MCP server.** ModelAnvil serves MCP at `http(s)://<host>/mcp`. Claude Code and Claude desktop call its tools directly. See [Agent access](agents.md) for scopes and protocol details.
- **`anvil` CLI.** Every MCP tool is also a command, with JSON output for agents and readable output for people. It works anywhere a shell does, including CI.

## Install the CLI

```bash
pip install ./cli          # from a ModelAnvil checkout; needs Python 3.9+ and nothing else
anvil login                # opens the browser to approve access (OAuth with PKCE)
anvil status               # server, sign-in, default project, tools available
```

No browser, or a script? Use an API key from **Settings → API keys**:

```bash
anvil login --api-key mkv_...            # saved to ~/.config/modelanvil/cli.json (owner-only)
export MODELANVIL_API_KEY=mkv_...        # or per process, nothing saved
```

`--url` (or `MODELANVIL_URL`) points at another server; the default is `http://127.0.0.1:8000`. With more than one project, set a default with `anvil use <project id>` or pass `--project`.

## Connect Claude Code

**Over HTTP (recommended).** Claude Code signs in with OAuth on first use:

```bash
claude mcp add --transport http --scope user modelanvil http://127.0.0.1:8000/mcp
```

Then run `/mcp` in Claude Code and choose **modelanvil** to sign in. Pick the project and permissions on ModelAnvil's consent page. `anvil setup claude-code` prints this command for your server, and `--run` runs it.

**With an API key**, for headless use:

```bash
claude mcp add --transport http --scope user modelanvil http://127.0.0.1:8000/mcp \
  --header "Authorization: Bearer $MODELANVIL_API_KEY"
```

**Through the CLI**, reusing `anvil login`:

```bash
claude mcp add --scope user modelanvil -- anvil mcp
```

Claude Code can also just run `anvil` commands in its shell. Install the skill so it knows the loop:

```bash
anvil setup skill                 # into ~/.claude/skills/modelanvil
anvil setup skill --dir .         # or into this project's .claude/skills
```

## Connect Claude desktop

Claude desktop starts local MCP servers from its config file. `anvil mcp` is a small stdio server that forwards to ModelAnvil with your saved sign-in, so it works with a ModelAnvil on `localhost`:

```bash
anvil login
anvil setup claude-desktop --write    # adds "modelanvil" to claude_desktop_config.json (keeps a .bak)
```

Restart Claude desktop. Without `--write`, the command prints the entry to add yourself:

```json
{ "mcpServers": { "modelanvil": { "command": "/path/to/anvil", "args": ["mcp"] } } }
```

If your ModelAnvil has a public `https://` address, you can instead add it under **Settings → Connectors → Add custom connector** with the URL `https://<host>/mcp`. Custom connectors are reached from Anthropic's servers, so a `localhost` address will not work there.

## The loop from a terminal

```bash
anvil upload-dataset --name support --content @examples.jsonl     # format follows the extension
anvil start-fine-tune --dataset-revision 12 --wait                 # prints progress, then the report
anvil get-training-report --run-id <run>                           # verdict, meaning, suggested next step
anvil evaluate-training-run --run-id <run> --wait
anvil compare-run-to-base --run-id <run> --questions "How do I reset my password?"
anvil chat <model id> "How do I reset my password?"
anvil deploy-model --name support-bot --model-version <output model id>
anvil publish-to-hub --run-id <run> --repo-id you/support-slm
```

- `anvil tools` lists every command; `anvil <command> --help` shows its flags, built from the tool's schema.
- String flags accept `@file` (and `@-` for stdin). Arrays repeat the flag (`--models a --models b`); objects take JSON.
- `anvil call <tool> key=value …` runs any tool by name, including ones newer than your CLI. `anvil tools --refresh` caches the server's own list so they get flags too.
- Output is JSON when piped or with `--json`. Errors come back as `{"error": …, "exit_code": …, "details": …}`.
- Exit codes: `0` done, `1` the action failed (for example no compute for training), `2` bad input, `3` sign-in needed, `4` server unreachable.

## Gate a model in CI

`anvil gate` evaluates a training run against its base model and turns the result into an exit code, so a CI job fails when a new model is worse:

```bash
anvil gate --training-run <run> --max-wait 1800      # or: anvil gate --evaluation <evaluation id>
```

| Exit | Meaning |
| --- | --- |
| `0` | Pass: the candidate beats the baseline decisively (at least 30 cases, uncertainty intervals apart) and no slice regressed. |
| `5` | Regression: the candidate is decisively worse overall, or on any slice. |
| `6` | Incomplete: still running when `--max-wait` ran out, failed, cancelled, or too small or too close to call. Incomplete never passes. |
| `3` | Sign-in or permission problem (the key needs `evals:write` to start an evaluation, `modelanvil:read` to gate an existing one). |
| `4` | The server is unreachable. |
| `1` | Any other failure. |

Running it again reuses the same evaluation for the same model and suite instead of starting a new one, so a retried CI job doesn't queue duplicate work. The JSON answer has the sample count, both accuracies with their 95% intervals, and the improved and regressed slices. A GitHub Actions example:

```yaml
- name: Regression gate
  env:
    MODELANVIL_URL: ${{ vars.MODELANVIL_URL }}
    MODELANVIL_API_KEY: ${{ secrets.MODELANVIL_API_KEY }}   # a project key with evals:write only
    MODELANVIL_PROJECT: ${{ vars.MODELANVIL_PROJECT }}
  run: |
    pip install ./cli
    anvil --json gate --training-run "${{ inputs.training_run }}" --max-wait 1800 > gate.json
```

The step fails on any non-zero exit. Read `gate.json` for the reason. The key is never printed.

## A CLAUDE.md snippet

Add this to a project's `CLAUDE.md` if Claude should use ModelAnvil there:

```markdown
## ModelAnvil
Small language models for this project are trained in ModelAnvil (`anvil` CLI, or the `modelanvil` MCP server).
- Run `anvil status --json` first. Exit 3: ask me to run `anvil login`. Exit 4: the server is not running.
- Loop: upload-dataset → start-fine-tune --wait → get-training-report → evaluate-training-run --wait → compare-run-to-base → deploy-model.
- Ask before training, deploying or publishing. Follow the report's `suggested_next` when retraining.
```
