// A headless stand-in for the phone page, for tests and checks (experimental phone helper).
//
// Pairs with a phone link, reports itself ready, then runs the cases it is given with the same
// runtime the phone page uses (modelanvil/compute/phone/llama.js) and sends back token ids.
//
//   node scripts/phone_node_client.mjs <https://host:port> <pairing code> [--cases N] [--idle-seconds S] [--name NAME]
//
// The link uses a self-signed certificate, so run it with NODE_TLS_REJECT_UNAUTHORIZED=0 on a
// network you trust (a phone shows a certificate warning once instead). Prints one JSON line per case.
import { createHash } from 'node:crypto';
import { Llama, parseSafetensors } from '../modelanvil/compute/phone/llama.js';

const [base, code, ...rest] = process.argv.slice(2);
if (!base || !code) {
  console.error('usage: node scripts/phone_node_client.mjs <https://host:port> <pairing code> [--cases N] [--idle-seconds S]');
  process.exit(2);
}
const option = (name, fallback) => { const i = rest.indexOf(name); return i >= 0 ? rest[i + 1] : fallback; };
const maxCases = Number(option('--cases', Infinity));
const idleSeconds = Number(option('--idle-seconds', 120));
const name = option('--name', 'Node phone');
let token = null;
let loaded = null;

async function call(path, body, raw = false) {
  const response = await fetch(new URL(path, base), {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (raw) return response;
  if (response.status === 204) return null;
  const value = await response.json();
  if (!response.ok) throw new Error(`${path}: ${response.status} ${value.error}`);
  return value;
}

async function model(unit) {
  if (loaded && loaded.key === unit.model.key) return loaded.model;
  let config = null;
  const tensors = {};
  for (const file of unit.model.files) {
    const response = await call(`/v1/files/${file.sha256}`, undefined, true);
    if (!response.ok) throw new Error(`download ${file.name}: ${response.status}`);
    const bytes = Buffer.from(await response.arrayBuffer());
    if (bytes.length !== file.size || createHash('sha256').update(bytes).digest('hex') !== file.sha256) throw new Error(`${file.name} checksum`);
    if (file.name === 'config.json') config = JSON.parse(bytes.toString('utf8'));
    else Object.assign(tensors, parseSafetensors(bytes));
  }
  loaded = { key: unit.model.key, model: new Llama(config, tensors, { maxTokens: Math.max(unit.max_context, 512) }) };
  return loaded.model;
}

const state = (extra = {}) => ({ state: { charging: true, battery_percent: 90, battery_supported: true, runtime_ok: true,
  memory_bytes: 4 * 1024 ** 3, reason: 'ready', working: false, cases_done: done, ...extra } });

let done = 0;
const paired = await call('/v1/pair', { code, name });
token = paired.token;
console.log(JSON.stringify({ paired: paired.name, phone_id: paired.phone_id }));
await call('/v1/heartbeat', state());
let idleSince = Date.now();
let lastBeat = Date.now();
while (done < maxCases && Date.now() - idleSince < idleSeconds * 1000) {
  if (Date.now() - lastBeat > 10000) { await call('/v1/heartbeat', state()); lastBeat = Date.now(); }
  const unit = await call('/v1/work/next?wait=5', {});
  if (!unit) continue;
  const instance = await model(unit);
  const started = Date.now();
  const result = instance.generate(unit.prompt_ids, unit.max_new_tokens, unit.eos_ids);
  await call(`/v1/work/${unit.unit_id}/result`, { tokens: result.tokens, finish: result.finish, seconds: result.seconds });
  done += 1;
  idleSince = Date.now();
  console.log(JSON.stringify({ case: done, prompt_tokens: unit.prompt_ids.length, tokens: result.tokens, finish: result.finish,
    seconds: (Date.now() - started) / 1000 }));
  await call('/v1/heartbeat', state({ working: true }));
  lastBeat = Date.now();
}
