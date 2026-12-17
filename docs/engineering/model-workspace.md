# Model acquisition and local chat

ModelAnvil now acquires immutable model snapshots, runs local text inference and streams actual responses in Chat. These capabilities are independently implemented in ModelAnvil.

## Start locally

Install the existing application requirements, then the optional runtime in the same API and worker environment:

```sh
.venv/bin/pip install -r requirements.inference.txt
.venv/bin/python manage.py migrate
.venv/bin/python manage.py setup_model_import --tenant-id TENANT_UUID --run
```

Keep that dedicated import worker running. In Models, search Hugging Face, inspect a pinned 40-character commit, review its license and select the import pool. Downloads retain partial bytes, resume with HTTP Range and verify each file before registering a draft version. Cancellation and worker lease expiry prevent candidate publication. Reconciliation can retry an interrupted worker attempt; repeat the same import key to retrieve an existing import.

Local imports accept selected Safetensors weights plus config/tokenizer files, or one GGUF file. Select MLX for compatible Apple Silicon snapshots. Uploads become project-scoped committed artifacts; the server computes hashes and rechecks bytes before loading. Files never supply arbitrary server paths or executable model code. Supported text Safetensors checkpoints must contain architecture-compatible tensor shapes, including tied-weight aliases. GGUF imports use the pinned optional GGUF reader in a separate process with a 20-second deadline, validate complete nonoverlapping tensor payloads and retain their actual embedded tokenizer/template metadata. Structural validation does not establish a successful model load or production readiness. Each snapshot is limited to 64 files and 8 GiB, with an 8 MiB limit for auxiliary files.

Hub inspection reports architecture, parameter count, each file’s bytes, license/access terms and current import/chat/training eligibility before launch. The current [Hugging Face download destinations](https://huggingface.co/docs/hub/models-downloading) include `us.aws.cdn.hf.co` and `us.gcp.cdn.hf.co`; the installation default includes these exact HTTPS origins. Existing project policies are not expanded automatically. Installation owners with a custom origin list and project administrators must review the necessary CDN destinations. Unknown origins and cross-origin credential forwarding remain blocked.

Private/gated access uses operator-managed `MODELANVIL_HUB_TOKENS`, a JSON object keyed by `TENANT_UUID:PROJECT_UUID`. Put the secret in the service environment; do not send it in browser imports or commit it to source. The client ignores ambient Hugging Face credentials. Access permission and license acceptance remain the operator/user's responsibility.

## Chat and API

Chat offers an explicit device, bounded generation controls, system prompt, imported template or fixed ChatML override, cancellation, regeneration, JSON export and project-scoped saved conversations. The arena runs two models sequentially on the same input; each has an explicit device. It reports actual input/output tokens and elapsed time including loading. Completed imported or trained transformer candidates can be selected. Saved comparisons retain both actual outputs, exact input and inference references; generation settings must match except for device. Optional compatible providers use exact operator-configured endpoint/model/credential targets with explicit project-administrator approval in Privacy settings. Chat shows the data destination before sending; credential values stay on the server. See [provider configuration and limits](private-data-policy.md#optional-compatible-chat-providers).

`POST /api/v1/chat-comparisons/` verifies each output against the completed inference record’s digest and requires the creating principal’s accessible requests. Retrying the same pair, even in reversed input order, returns its original comparison. A stable randomized A/B assignment hides identities in the comparison response until an engineer records A, B, tie or neither at `/api/v1/chat-comparisons/COMPARISON_UUID/vote/`. The same-voter exact retry is idempotent; changing an existing vote fails with a conflict. The browser saves comparisons, reopens them with conversations and exports their recorded preferences. This is an informal arena preference: the generating user chose the models and saw sequential generation, so it is not a formally blinded held-out review or release qualification. Local model pairs can enter a separate independent annotation review. External-provider pairs remain informal and cannot enter that local model review workflow.

The compatible endpoints are `GET /api/v1/inference/models` and `POST /api/v1/inference/chat/completions`. Use a project-scoped API key and, for a tenant-wide key, an accessible `X-Project-ID`. The model identifier is an accessible local version UUID or an installed, project-approved external provider target UUID. Verified CPU training bases are also listed alongside their completed candidates, with actual load state kept separate from structural eligibility. The body accepts `model`, text `messages`, `max_tokens` (1–256), `temperature` (0–2), `seed`, `stream` and `stream_options.include_usage`. ModelAnvil extensions are `device` (`cpu`, `mps:0`, `mlx:0`, or `external` for an enabled provider target) and `prompt_format` (`model`, `plain`, `chatml`). Unknown options fail explicitly. Completed [native four-bit adapter candidates](native-apple-adapter-training.md) require `mlx:0` and verified training lineage.

```sh
curl --fail http://127.0.0.1:8000/api/v1/inference/chat/completions \
  -H "Authorization: Bearer $MODELANVIL_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_VERSION_UUID","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":12,"device":"cpu","stream":true,"stream_options":{"include_usage":true}}'
```

Streaming sends standard completion chunks, optional measured usage and `[DONE]`. The runtime unloads and releases its process slot before `[DONE]`; disconnect also closes it. A never-consumed response releases its model on close. Completed usage is recorded once per request with input/output digests; raw prompts are not stored in the inference ledger. Saving a conversation explicitly stores its messages. Without `Idempotency-Key`, each HTTP request creates a new inference. With the optional header, a completed retry returns its original request ID, text and measured usage without loading/generating again. JSON and SSE are supported; replayed SSE frames carry saved text, not newly generated tokens. The header is scoped by tenant, actor, project, method, path, normalized options and model/provider identity. Changed input/pins, pending/interrupted and failed/cancelled keys return 409 and are never silently re-executed. A new key explicitly authorizes another generation. Current authentication, resource grants, model/artifact identity and provider policy still apply before and during replay.

Safetensors inference supports bounded Llama, Qwen2, Mistral, Gemma and GPT-2 models, loads at most 1.5 billion parameters/2 GiB of stored weights in FP32, verifies complete finite weights and checks GPU capacity before allocation. The default envelope was measured on an Apple M5 Pro: Qwen2.5-0.5B (494M parameters) loaded on `mps:0` in 3.2 s at 1.98 GB allocated and generated 48 tokens at 25.6 tokens/s. Each load still requires 4x the stored weights plus 256 MiB of device headroom. Context is limited to the model capacity or 2,048 tokens, whichever is smaller; overflow fails without truncation. MLX supports compatible Llama/Qwen2/Mistral/Gemma snapshots on `mlx:0` with recommended memory headroom checks. GGUF uses the pinned `xllamacpp` llama.cpp engine on CPU (at most 1 GiB of weights), with exact native template/token counting, measured cancellation usage and a private authenticated session; GPU GGUF requires a qualified build and is deliberately unavailable here. Base models without a chat template accept a single raw user prompt.

Admission allows one model per API process and uses exclusive POSIX file locks across cooperating local API/transformer-training processes under the same OS account. `mps:0` and `mlx:0` share the Apple GPU lock. All processes must use the same private `MODELANVIL_DEVICE_LOCK_ROOT`; the default is the account’s system temporary directory. Locks remain held through model/optimizer cleanup, release on close/cancellation/failure and are released by the OS after process death. Busy requests fail before model allocation; training preflight and launch reject observed contention before creating a job or reserving budget. A later execution race fails without allocating the GPU and settles only previously committed steps. This is local exclusive admission, not multi-host scheduling or a reservation against unrelated applications. Other device vendors, OS accounts, remote workers and multiple-device groups remain unqualified. The local Django development server is for loopback use; authenticated TLS deployment and verification from a second machine remain pending. Completed ModelAnvil LoRA candidates use a verified local-base loader; arbitrary imported adapters and quantized Safetensors remain unsupported. Imported versions stay draft; a successful completion records load evidence, not production qualification.

## Evidence and reproduction

The Mac pilot imported the pinned SmolLM2-135M snapshot through the worker after priming 1 MiB of partial weights. CPU PyTorch, MPS, MLX and a real F16 GGUF conversion produced the same 12-token greedy completion. The browser streamed a CPU/MLX pair and saved the conversation. See [recorded evidence](verification/model-workspace-mac-2026-10-11.json).

```sh
.venv/bin/python scripts/qualify_model_workspace.py \
  --output /private/tmp/modelanvil-workspace-new-pilot --mlx \
  --resume-source /absolute/path/to/pinned-Smollm2-snapshot \
  --gguf /absolute/path/to/converted-model.gguf
```

The output directory must be new; the command creates its own database and artifacts. GGUF conversion must use an architecture-compatible llama.cpp converter and retains source provenance in the separate conversion record. Automated API tests additionally exercise real tiny transformer weights, corrupt bytes, scoped access, upload references, lease fencing, exact streamed/framework output and immediate arena handoff. NVIDIA, AMD and Intel qualification remain pending; this pilot covers only this Mac and this bounded model.

TASK-42 extends local training admission with database device reservations bound to fenced attempts across pools/tenants, plus fresh claim-time hardware/runtime/budget checks. [Current coordination contract and verification](verification/task42-device-admission-2026-10-23/report.md) describe the shared database/private-lock-root envelope and registration refresh. Historical GPU execution evidence does not qualify the new admission contract.

CPU GGUF reproduction (the model file must be locally verified and licensed):

```sh
MODELANVIL_GGUF_TEST_MODEL=/absolute/path/to/verified.gguf python manage.py test modelanvil.runners.test_gguf_runtime --tag=gguf --noinput
```

The [reference conversion/runtime receipt](verification/task74-cache-replacement-2026-10-23/report.md) records the public model, exact converter commit, GGUF hash and observed limits. No network download occurs during model loading or generation.

The [23 October CPU arena receipt](verification/task19-cpu-arena-2026-10-23/report.md) records an actual three-step pretrained candidate versus its pinned base over self-hosted loopback HTTP, administrator opt-in, real browser streaming/cancellation, saved informal preferences and credential/scope revocation tests. The fixture makes no third-party service, quality-improvement or production claim.

## Inference retries, measured cancellation and transport qualification

Keyed responses expose `Idempotency-Replayed` and `Idempotency-Retention: 604800`. The seven-day replay window is logical retention; physical cache deletion is lazy on expired-key reuse or explicit operator cleanup. The replay cache contains generated output, while the measured inference ledger retains digests and counts. Pending keys with ambiguous process interruption remain conflicts; automatic retry/recovery is not claimed. Replays preserve historical metrics and do not create another inference ledger row. Successful output and ledger completion commit atomically.

```sh
python manage.py purge_expired_inference_replays
python manage.py purge_expired_inference_replays --apply
```

The command previews by default, deletes only expired completed inference replay records with `--apply`, and preserves pending keys, product conversations and measured inference history. Requests without a replay key do not store their output in this cache.

Closing a local stream preserves observed computed-token counts when the runtime supplies them. PyTorch and CPU reference counts come from actual generated IDs, MLX uses its generation counter, and CPU GGUF reads the native computed counter after stopping native work. Prefetched/computed tokens can exceed delivered text; text chunks are not used as token estimates. Unknown upstream-provider partial usage remains unavailable. Cancellation never marks a partial result as a completed replay.

`Accept: text/event-stream` is supported for `stream: true`; incompatible non-streaming requests return a structured 400. Unknown compatibility options such as tools, `top_p`, logprobs or multiple completions remain explicitly unsupported rather than silently ignored. CORS still requires an allowed origin in production, with project/replay request headers and replay response metadata permitted.

`scripts/inference_protocol_client.py` is a separate stdlib wire client importing neither ModelAnvil nor Django. The production integration fixture verifies real CPU weights over CA/hostname-verified TLS from the Mac host and a separate container network namespace, then verifies stable JSON/SSE replay after restarting the API. It refuses an untrusted CA, tests scoped keys and structured context/output/option errors, and checks that repeated results produced four actual inference rows rather than duplicate usage. This proves the tested one-host network configuration, not a physical second machine, GPU runtime or production capacity. [Current bounded API receipt](verification/task20-inference-api-2026-10-23/report.md).
