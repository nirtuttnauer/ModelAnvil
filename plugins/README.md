# Bundled plugins

Example plugins that ship with ModelAnvil. Install them from the **Plugins**
page, or copy one as the starting point for your own. See
[docs/plugins.md](../docs/plugins.md) for the manifest format and how each part
is sandboxed.

| Folder | Adds |
| --- | --- |
| `text-toolkit` | Tools `count_words` and `find_pattern`; recipe *Clean support notes* |
| `qa-metrics` | Four evaluation metrics; panel *Metric playground* on Evaluate |
| `prompt-workbench` | Panel *Context budget* on Overview; recipe *Instruction pairs from notes* |

To package one for upload: `cd plugins/text-toolkit && zip -r ../text-toolkit.zip .`
