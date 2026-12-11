// Runs evaluation cases off the page's main thread (experimental phone helper).
//
// Messages in:  {type: 'run', unit, token}   run one case (downloads and checks the model first)
//               {type: 'stop'}               finish the current step, then return what was made
// Messages out: {type: 'progress', phase, done, total, bytes, totalBytes}
//               {type: 'result', unitId, result: {tokens, finish, seconds, promptSeconds, answerSeconds, promptTokens}}
//               {type: 'error', unitId, message}
import { Llama, parseSafetensors, unsupported } from './llama.js';

let stopRequested = false;
let loaded = null; // {key, model}
const CACHE = 'modelanvil-phone-weights-v1';

function post(message) { self.postMessage(message); }
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

async function sha256Hex(buffer) {
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function openCache() {
  try { return await caches.open(CACHE); } catch { return null; } // Cache Storage is optional
}

async function fetchFile(file, token, progress) {
  const url = `/v1/files/${file.sha256}`;
  const cache = await openCache();
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buffer = await hit.arrayBuffer();
      if (buffer.byteLength === file.size && (await sha256Hex(buffer)) === file.sha256) { progress(file.size); return buffer; }
      await cache.delete(url);
    }
  }
  const response = await fetch(url, { headers: { Authorization: `Bearer ${token}` }, cache: 'no-store' });
  if (!response.ok) throw new Error(`Could not download ${file.name} (${response.status}).`);
  const reader = response.body.getReader();
  const buffer = new Uint8Array(file.size);
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.byteLength > file.size) throw new Error(`${file.name} is larger than expected.`);
    buffer.set(value, received);
    received += value.byteLength;
    progress(value.byteLength);
    if (stopRequested) { await reader.cancel(); throw new Error('stopped'); }
  }
  if (received !== file.size) throw new Error(`${file.name} downloaded incompletely.`);
  if ((await sha256Hex(buffer.buffer)) !== file.sha256) throw new Error(`${file.name} did not match its checksum.`);
  if (cache) {
    try { await cache.put(url, new Response(buffer.buffer)); } catch { /* storage full: keep it in memory only */ }
  }
  return buffer.buffer;
}

async function ensureModel(model, token, maxContext) {
  if (loaded && loaded.key === model.key && loaded.model.maxTokens >= maxContext) return loaded.model;
  loaded = null; // free the old model before downloading the next
  const totalBytes = model.files.reduce((sum, file) => sum + file.size, 0);
  let bytes = 0;
  const progress = (n) => { bytes += n; post({ type: 'progress', phase: 'download', bytes, totalBytes }); };
  let config = null;
  const tensors = {};
  for (const file of model.files) {
    const buffer = await fetchFile(file, token, progress);
    if (file.name === 'config.json') config = JSON.parse(new TextDecoder().decode(buffer));
    else Object.assign(tensors, parseSafetensors(buffer));
    await tick();
  }
  if (!config) throw new Error('The model has no config.json.');
  const problem = unsupported(config);
  if (problem) throw new Error(problem);
  const instance = new Llama(config, tensors, { maxTokens: Math.max(maxContext, 512) });
  loaded = { key: model.key, model: instance };
  return instance;
}

async function run(unit, token) {
  stopRequested = false;
  const model = await ensureModel(unit.model, token, unit.max_context);
  const started = performance.now();
  let promptDone = null;
  const steps = model.steps(unit.prompt_ids, unit.max_new_tokens, unit.eos_ids, { shouldStop: () => stopRequested });
  for (;;) {
    const next = steps.next();
    if (next.done) {
      const end = performance.now();
      const promptAt = promptDone ?? end;
      return { ...next.value, promptSeconds: (promptAt - started) / 1000, answerSeconds: (end - promptAt) / 1000 };
    }
    if (next.value.phase === 'prompt' && next.value.done === next.value.total) promptDone = performance.now();
    post({ type: 'progress', ...next.value });
    await tick(); // let a 'stop' message in
  }
}

self.onmessage = async (event) => {
  const message = event.data || {};
  if (message.type === 'stop') { stopRequested = true; return; }
  if (message.type !== 'run') return;
  try {
    const result = await run(message.unit, message.token);
    post({ type: 'result', unitId: message.unit.unit_id, result });
  } catch (error) {
    if (stopRequested && String(error && error.message) === 'stopped') {
      post({ type: 'result', unitId: message.unit.unit_id, result: { tokens: [], finish: 'paused', seconds: 0 } });
    } else {
      post({ type: 'error', unitId: message.unit.unit_id, message: String((error && error.message) || error) });
    }
  }
};
