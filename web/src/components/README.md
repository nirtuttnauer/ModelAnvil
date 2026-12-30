# Web component layout

Components are grouped by the product area they serve. New files should go into
the folder of the page or workflow that owns them; only the primitive barrel
(`ui.tsx`) stays at this level.

| Folder | Scope |
| --- | --- |
| `primitives/` | Design-system primitives and accessibility helpers; re-exported by `ui.tsx` |
| `shared/` | Cross-feature building blocks (charts, drafts, feedback states, identifiers, inspectors, pickers, form editors, Markdown) |
| `shell/` | App chrome and global surfaces (navigation, settings, update banner, welcome, workspace search, live team) |
| `access/` | Accounts, team access, agent connections, connected apps and remote servers |
| `operations/` | Jobs, budgets, compute/workers, system monitor, traffic capture and run history |
| `datasets/` | Dataset import, mixing, version inspection, bank acquisition and corpus building |
| `context/` | Context/recipe authoring, folder sync, embeddings, retrieval and RAG answers |
| `training/` | Guided training, dataset previews, teacher data, preflight checks, progress and training controls |
| `evaluation/` | Evaluation, comparison, alignment verdicts, reports, regression and stress tests |
| `models/` | Model registration, hub import/publish, builds, capabilities, export and hardware fit |
| `deploy/` | Model deployments and live deployment controls |
| `labeling/` | Labeling rooms: bringing files in, marking each kind of item, answering together and results |
| `annotation/` | Labeling campaigns, review feedback and self-improvement suggestions |
| `releases/` | Release gates and candidate review |
| `plugins/`, `specialists/` | Plugin panels and specialist jobs |
| `overview/` | Overview cards and onboarding/setup readiness |
| `run-detail/` | Durable run detail panels and reports |
| `chat/`, `alignment/`, `delight/` | Chat companions, alignment answers and optional fun touches |

Feature styles live with the component that owns them (for example
`shared/charts.css`); shared stylesheets such as `shared/workbench-components.css`
may be imported by components in other folders. Page-level layout styles live in
`../pages/styles/`. `web/tests/css-policy.test.mjs` scans every stylesheet
recursively, so keep component CSS free of color literals, `!important`, retired
classes and physical left/right properties.
