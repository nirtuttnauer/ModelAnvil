# Observability

The **Logs & metrics** page (Operations group, `#observability`) has three views.

* **Live logs** polls `GET /api/v1/observability/logs/?after=<seq>` every 2 seconds. Filters: `level`
  (comma list), `source` (`http`, `inference`, `training`, `evaluation`, `jobs`, `system`) and `q`.
* **Inference metrics** reads `GET /api/v1/observability/inference/?window=1h|24h|7d`: request count,
  error rate, p50/p95 latency, tokens per second and tokens, per time bucket and per model. It is computed
  from stored `InferenceRequest` rows, so it survives restarts and follows project access.
* **Job timeline** reads `GET /api/v1/observability/timeline/?window=…`: training, evaluation and alignment
  runs plus jobs that back none of them, with queue wait, run time and progress.

## Structured events

Code records an event with `modelanvil.ops.telemetry.emit(source, "Fixed sentence", **scalar_fields)`.
Events go to the in-memory log buffer (latest 2,000 per process) and to stdout as JSON with `event`,
`source` and `fields`. Job, run and training-step changes are recorded by `post_save` signals
(`modelanvil/ops/signals.py`); chat completions by `record_completion`; every request by
`RequestTelemetryMiddleware` (buffer only; set `MODELANVIL_EVENT_STDOUT_LEVEL` to change what reaches stdout).

Privacy follows `core/logging.py`: the raw text of ordinary log records never enters the buffer, fields are
scalars only, secret-looking keys and values (API keys, bearer tokens) are dropped, and routes are logged as
URL patterns without identifiers. Viewers see their own tenant's entries (and, inside a project, that
project's); process-wide entries without a tenant can come from any workspace, so they are shown to admins and
owners only when the installation has a single workspace, and otherwise only to platform staff
(keys created by an `is_staff` user).

## Prometheus

Set `MODELANVIL_PROMETHEUS_TOKEN` and scrape `/metrics` with `Authorization: Bearer <token>`. Without the
variable the endpoint answers 404. Metrics: `modelanvil_http_requests_total`,
`modelanvil_http_request_duration_seconds`, `modelanvil_inference_requests_total`,
`modelanvil_inference_duration_seconds`, `modelanvil_inference_{prompt,completion}_tokens_total`,
`modelanvil_run_transitions_total`, `modelanvil_training_steps_total`, `modelanvil_log_records_total`.
Values are per process. An OpenTelemetry Collector can ingest them with its Prometheus receiver.

```yaml
scrape_configs:
  - job_name: modelanvil
    metrics_path: /metrics
    authorization: { credentials: "<token>" }
    static_configs: [{ targets: ["modelanvil:8000"] }]
```
