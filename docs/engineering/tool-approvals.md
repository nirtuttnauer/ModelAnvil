# Tool-call approvals

A tool run admitted with `approval: "ask"` stops before each tool call and waits for the person who started it. The Tools tab sends `ask` by default ("Ask me before each tool call"). API clients that omit the field keep the previous `auto` behavior, which is still bounded by the project's Privacy grants.

- While waiting, `GET /api/v1/tools/jobs/{id}/` returns `awaiting_approval` (call id, tool name, arguments, MCP target or `python`) and `can_approve`.
- `POST /api/v1/tools/jobs/{id}/approval/` with `{"call_id", "decision"}` answers it. `approve` runs this call, `deny` skips it and tells the model the person declined, and `always` runs it and saves a standing rule for that tool and target. Only the run's owner can answer.
- Standing rules are per person and per project: `GET /api/v1/tools/approval-rules/` lists them and `POST /api/v1/tools/approval-rules/{id}/delete/` removes one.
- No answer within 10 minutes counts as a denial. A worker restart while waiting fails the run rather than resuming a stale question.
- Every request, decision (including `rule` and `timeout` sources) and denial is a committed trace event, and trace validation rejects any `ask` dispatch without a recorded approval.
