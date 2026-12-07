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
| `dataset-hygiene` | Tools `find_pii` and `find_duplicates`; recipe *Strip email boilerplate* |
| `calculator` | Tools `calculate` and `convert_units` |
| `answer-style` | Five answer-style evaluation metrics |
| `slm-presets` | Four training presets for small language models |
| `llm-presets` | Three training presets for 7B–14B models |
| `training-planner` | Panels *Memory and time planner* (Fine-tune) and *Chat template preview* (Recipes) |
| `_template` | The starter: one of each contribution type. Not listed in the app |

Develop and package with the authoring kit:

```sh
python manage.py plugin new my-plugin          # copy _template to plugins/my-plugin
python manage.py plugin validate plugins/my-plugin
python manage.py plugin test-tool plugins/my-plugin reverse_text '{"text": "hi"}'
python manage.py plugin pack plugins/my-plugin # writes my-plugin-0.1.0.zip
```
