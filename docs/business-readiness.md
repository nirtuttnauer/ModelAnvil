# Business readiness

17 December 2026. This page is for a team deciding whether a ModelAnvil pilot fits. It is not a
certification, a compliance statement or a production-qualification claim. The
[capability ledger](engineering/capability-ledger.md) and
[supported-capabilities.json](engineering/supported-capabilities.json) remain canonical, and
`production_qualified` is false for every operation.

## What is real today

**Integrated execution.** The named code path ran end to end on bounded inputs for: source and
document import, CPU and Apple bounded post-training, durable CPU evaluation, the decision report,
export and local serving, one team-labeling cycle, RAG/context work, the worker/artifact control
plane, and Playground chat and comparisons. "Integrated execution" means the workflow ran; it does
not mean the model is good, the hardware is qualified or the installation is production-ready.

**Not production-qualified.** There is no hardware-qualified path. CUDA, ROCm and XPU training are
configuration only: no run on those devices is recorded. There is no uptime, support, recovery-time
or recovery-point commitment. The restore drill covers one topology. There are no SOC 2, ISO 27001,
HIPAA or PCI DSS certifications. Treat regulated or customer-sensitive data as a decision your own
review must make, not something this product certifies.

**What a pilot can establish.** Whether your team can take its own data through
import → train → evaluate → decide → export → load, on your hardware, with a record your reviewers
accept. That is a useful answer even while production qualification stays open.

## Pilot checklist

Each item maps to an operation in the capability ledger. Record the result; do not infer a higher
level from a green screen.

| # | Question | Evidence to keep | Ledger level |
| --- | --- | --- | --- |
| 1 | Can you import your data with protected source groups and a versioned snapshot? | Dataset revision id, source hashes, validation report | Integrated execution |
| 2 | Do your model and device fit a shipped training profile? | Run id, profile, device, step count, final loss, exported candidate id | Integrated execution for named profiles; configuration only for CUDA/ROCm/XPU |
| 3 | Can a held-out evaluation compare candidate and base and produce a decision you accept? | Evaluation run id, suite version, case count, decision report, explicit accept/reject | Integrated execution; small samples stay inconclusive |
| 4 | Can the chosen export be loaded by an independent consumer? | Export id, file hashes, consumer command and output | Integrated execution |
| 5 | Does the Playground show the exact model, its base and its training run, and does generation behave as expected? | Model version id, base id, run id, prompt, settings, saved comparison | Integrated execution; no quality claim |
| 6 | Can an operator back up and restore this installation? | Backup location, restore drill output, `production_qualified: false` | Integrated execution, one topology |
| 7 | Who is accountable for data retention, access and the go/no-go decision? | Named owner, retention period, approved data classes | Organizational gate, not a capability claim |

Stop the pilot if any answer depends on a device, dataset size or deployment topology the ledger does
not name. Open a question instead of assuming the general case.

## Playground and in-app models

Models trained in the app appear in the Playground with their recorded lineage where the API reports
it: the exact base model version and the training run, each linked when the id is a real route.

A model with **no chat template** is a base completion model. The Playground keeps plain-text
formatting, labels the model as a base completion, sends only the latest prompt (no system message)
and starts at a sampling temperature instead of greedy decoding where the runtime allows it
(reference and vision profiles stay greedy). This avoids the repetition loop greedy decoding falls
into on small base models. It still does not make a base model answer questions like an
instruction-tuned chat model: a 5.77M-parameter from-scratch model, or any tiny base model, may only
continue text. Judge it on continuation and next-token behavior, not on Q&A.

Chat-template models keep their native template and their existing defaults.

## What is explicitly not claimed

- Production qualification, hardware qualification, compliance certification or a security
  guarantee.
- General model quality, benchmark leadership or instruction-following for a base model.
- Support for every GPU, every model format, every export consumer or every restore topology.
- That an executor is sandboxed. Executor code is trusted code.

For a concrete install and upgrade walk-through see [self-host install](self-host-install.md); for
the open installation gates see
[installation qualification](engineering/installation-qualification.md).
