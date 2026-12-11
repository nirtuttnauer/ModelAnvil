# Run evaluations on a phone while it charges (experimental)

A phone on the home Wi-Fi can answer evaluation cases for ModelAnvil overnight, in its web browser, while it charges. Nothing is installed on the phone: it opens a page that the computer serves, pairs with a one-time code, and runs the model in a background script on the page. The computer still owns the run. It sends each case, decodes and scores every answer with the same code as a local run, and records the result.

It is off by default. Turn it on, on the computer:

```
MODELANVIL_EXPERIMENTAL_PHONE_HELPER=1
```

## Using it

1. Open Infrastructure > Phones and choose **Add a phone**. This starts the **phone link** (the page server, port 47872) if it is off, and shows the address to open, the computer's certificate identity and a 12-character code. The desktop app restarts the link on launch while it is left on; outside it, run `python manage.py run_phone_link`.
2. On the phone, join the same Wi-Fi and open the address. The browser warns about the certificate once, because the computer signs its own; continue if the identity matches. The address includes the code, so the form is filled in. Name the phone and choose **Pair**.
3. Leave the page open with the phone plugged in. The phone gets its own pool, `Phone · <name>`. Queue an evaluation on that pool, the same way as on any worker pool. The run's evidence says it was answered on a phone browser.

## When the phone works

The page decides, and reports the reason to the computer, which shows it on the phone's row.

| Rule | What happens |
| --- | --- |
| Charging | Works only while charging and at 30% battery or more. Unplugging stops the case after its current step and hands it back to the computer; it is answered again when the phone is plugged in. |
| No battery reading | Safari and Firefox do not report charging. The page then asks the person to confirm "This phone is plugged in" and trusts that. |
| Heat | Phones slow down when hot. Two cases in a row slower than 0.6 of the best speed on that model start a 15-minute rest. |
| Weak charger | If the battery falls 2 points while charging and working, the charger cannot keep up: 30-minute rest. |
| Visible | Works only while the page is in front. A wake lock keeps the screen on; **Dim the screen** shows a black screen that keeps working. |
| Stop | **Stop for now** stops it until pressed again. |

A phone that has not checked in for 90 seconds is shown offline and gets no new cases. A case waits up to 15 minutes for a silent phone, then the attempt fails with "stopped checking in".

## What it can run

- Llama, Mistral and Qwen2 models in safetensors (F32, F16 or BF16), up to 400M parameters, with default or Llama 3 rope scaling. The page holds weights as 32-bit floats, so a 135M model needs about 540 MB of the phone's memory.
- A trained adapter must be merged first. Guided decoding, native tool calls and reference bundles are refused before the run starts.
- Greedy decoding only, up to 2,048 tokens of context. The computer tokenizes the prompt and decodes the returned token ids exactly as its own runtime does, so the same model gives the same answers as an evaluation on the computer (checked by the tests below).
- Speed (one CPU core, measured in Node 22 on a 2.1 GHz cloud Xeon): a 135M Llama shape reads a 128-token prompt in 13.5 s and writes about 3 tokens a second. It has not been timed on a real phone yet. At these speeds it suits small regression suites overnight, not big ones.

## How it works

| Part | Where |
| --- | --- |
| Phone page | `modelanvil/compute/phone/`: `index.html`, `phone.js` (pairing, battery and rules, work loop, en/he/es/de), `policy.js` (the rules above), `worker.js` (downloads and checks weights by SHA-256, keeps them in the browser cache, runs cases), `llama.js` (the model in plain JavaScript, with a KV cache and batched prompt reading). |
| Phone link | `modelanvil/compute/phone_link.py`: HTTPS server with the same self-signed certificate as home-computer helper mode, answering only loopback, private and link-local addresses. One worker thread per paired phone claims evaluation jobs on its pool and runs them with the normal evaluation worker. |
| Bridge | `modelanvil/compute/phone_eval.py`: hands cases from the evaluation to the phone (long polling), takes the answers back, checks them, and fails cleanly if the phone goes silent. The run's pins record device `phone`, runtime `modelanvil.phone-evaluation.v1` and a digest of the page's model code, so a changed page is a different runtime. |
| Pairing and state | `modelanvil/compute/phone_service.py`, models `PhoneHelper` and `PhonePairing`. |

## Security rules

- The link answers only devices on the local network, over TLS 1.2 or newer. It never opens a port on the router.
- Codes are 12 Crockford characters (60 bits), work once, expire after 10 minutes, and only their hash is stored. Wrong codes are limited to 10 a minute.
- A paired phone gets a random bearer token; only its hash is stored. Removing the phone revokes it.
- A phone can download only the files of the case it holds, and only by hash. It never sees datasets, other models or the database.
- The page has a strict content security policy (no inline scripts or styles, no other origins), cannot be framed, sends no referrer and opens in its own browsing context group (`Cross-Origin-Opener-Policy: same-origin`).
- Pairing, removing and turning the link on or off need an organization-scoped administrator key and are audited. Members can see phones.

## API

| Route | Who | What |
| --- | --- | --- |
| `GET /api/v1/home-computers/phones/` | member | `{enabled, can_manage, phones, link}`; `{enabled: false}` when the flag is off |
| `POST /api/v1/home-computers/phones/link/` | admin | `{enabled}`: start or stop the phone link |
| `POST /api/v1/home-computers/phones/pairing/` | admin | a new code, the addresses to open (with the code) and the certificate identity |
| `DELETE /api/v1/home-computers/phones/{id}/` | admin | remove the phone; its worker goes offline and its pool drains |

Phone protocol (HTTPS, port 47872): `GET /` and the page files, `GET /v1/hello`, `POST /v1/pair`, `POST /v1/heartbeat`, `POST /v1/work/next?wait=`, `POST /v1/work/{id}/result`, `POST /v1/work/{id}/release`, `GET /v1/files/{sha256}`, `POST /v1/unpair`.

## Checking it

- `web/tests/phone-llama.test.mjs` runs `llama.js` on four reference models made by `scripts/phone_runtime_fixtures.py` (grouped-query attention, untied BF16, Llama 3 rope in F16, Qwen2 with biases) and compares logits with the reference implementation (within 1e-4) and greedy tokens (exact), for whole, chunked and one-token prompt reading.
- `web/tests/phone-policy.test.mjs` covers the charging, heat and charger rules.
- `modelanvil/compute/test_phone_helper.py` covers pairing, the bridge, model checks, the link over real TLS, the API, and (with torch, Node and a file test database) an evaluation answered by `scripts/phone_node_client.mjs` acting as the phone, with the same answers as on the computer.
- `scripts/phone_browser_check.py tiny <new work dir> --screens <dir>` is the whole thing in a real browser: Chromium emulating a Pixel 7 opens the page, pairs by the code in the link, answers an evaluation, is unplugged as its second case arrives (it must hand the case back and stop), is plugged in again and finishes. It compares the answers with the same evaluation on the computer. Recorded run: [results](verification/phone-helper-2026-12-11/results.json), 6 of 6 answers identical, one case handed back on unplugging.

## Limits

- Not yet run on a physical phone. The browser run uses Chromium's phone emulation with a simulated battery.
- iPhones (Safari) do not report the battery, so the person confirms it is plugged in, and the page cannot see a weak charger there. No browser reports temperature; heat is inferred from speed.
- Evaluations only. Training on a phone is not planned for the browser: it would need gradients and far more memory.
- One page per phone, one case at a time, on one CPU core.
