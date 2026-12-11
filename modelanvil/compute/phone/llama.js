// A small, dependency-free runtime for Llama-family causal language models (experimental).
//
// Runs in a phone's browser (inside a Web Worker) and in Node for tests. It reads Hugging Face
// safetensors weights (F32, F16 or BF16; held as Float32 in memory), and supports the Llama,
// Mistral, Qwen2 and SmolLM layouts: RMSNorm, rotary embeddings (default or llama3 scaling),
// grouped-query attention, SiLU-gated MLP, optional q/k/v biases and tied embeddings.
// Decoding is greedy; the computer that sent the work tokenizes, detokenizes and scores.

export const RUNTIME_ID = 'modelanvil.phone-llama.v1';
export const ARCHITECTURES = ['LlamaForCausalLM', 'MistralForCausalLM', 'Qwen2ForCausalLM'];

const DTYPES = { F32: 4, F16: 2, BF16: 2 };

function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 0x1f;
  const fraction = h & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

let HALF_TABLE = null;
function halfTable() {
  if (!HALF_TABLE) {
    HALF_TABLE = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) HALF_TABLE[i] = halfToFloat(i);
  }
  return HALF_TABLE;
}

/** Parse one safetensors file. Returns {name: {dtype, shape, data: Float32Array}}. */
export function parseSafetensors(buffer, wanted = null) {
  const bytes = buffer instanceof ArrayBuffer ? new Uint8Array(buffer) : new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  if (bytes.byteLength < 8) throw new Error('Not a safetensors file.');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(view.getBigUint64(0, true));
  if (headerLength <= 0 || 8 + headerLength > bytes.byteLength) throw new Error('Not a safetensors file.');
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength)));
  const base = 8 + headerLength;
  const tensors = {};
  for (const [name, entry] of Object.entries(header)) {
    if (name === '__metadata__' || (wanted && !wanted(name))) continue;
    const size = DTYPES[entry.dtype];
    if (!size) throw new Error(`Unsupported weight type ${entry.dtype} in ${name}.`);
    const [start, end] = entry.data_offsets;
    const count = entry.shape.reduce((a, b) => a * b, 1);
    if (end - start !== count * size || base + end > bytes.byteLength) throw new Error(`Weight ${name} is truncated.`);
    const data = new Float32Array(count);
    const offset = bytes.byteOffset + base + start;
    if (entry.dtype === 'F32') {
      if (offset % 4 === 0) data.set(new Float32Array(bytes.buffer, offset, count));
      else for (let i = 0; i < count; i++) data[i] = view.getFloat32(base + start + i * 4, true);
    } else {
      const raw = offset % 2 === 0 ? new Uint16Array(bytes.buffer, offset, count) : Uint16Array.from({ length: count }, (_, i) => view.getUint16(base + start + i * 2, true));
      if (entry.dtype === 'F16') {
        const table = halfTable();
        for (let i = 0; i < count; i++) data[i] = table[raw[i]];
      } else {
        const bits = new Uint32Array(data.buffer);
        for (let i = 0; i < count; i++) bits[i] = raw[i] << 16;
      }
    }
    tensors[name] = { dtype: entry.dtype, shape: entry.shape, data };
  }
  return tensors;
}

/** Rotary settings from either config style: rope_theta/rope_scaling, or rope_parameters (transformers 5). */
export function ropeSettings(config) {
  const params = config.rope_parameters || {};
  const theta = params.rope_theta ?? config.rope_theta ?? 10000;
  let scaling = config.rope_scaling || null;
  if (!scaling && params.rope_type && params.rope_type !== 'default') scaling = params;
  if (scaling && (scaling.rope_type || scaling.type) === 'default') scaling = null;
  return { theta, scaling, type: scaling ? scaling.rope_type || scaling.type : 'default' };
}

/** Why this config cannot run here, or null when it can. */
export function unsupported(config) {
  const architecture = (config.architectures || [])[0];
  if (!ARCHITECTURES.includes(architecture)) return `This phone runtime supports ${ARCHITECTURES.join(', ')}; this model is ${architecture || 'unknown'}.`;
  const { scaling, type } = ropeSettings(config);
  if (scaling && type !== 'default' && type !== 'llama3') return `Rotary scaling "${type}" is not supported on phones yet.`;
  if (config.hidden_act && config.hidden_act !== 'silu') return `Activation ${config.hidden_act} is not supported on phones yet.`;
  // Qwen2 only slides with use_sliding_window; Mistral slides whenever a window is set.
  const window = config.sliding_window;
  if (window && (config.use_sliding_window || (architecture === 'MistralForCausalLM' && window < 2048))) return 'Sliding-window attention is not supported on phones yet.';
  if (config.mlp_bias) return 'MLP biases are not supported on phones yet.';
  if (config.quantization_config) return 'Quantized weights are not supported on phones yet.';
  const partial = (config.rope_parameters || {}).partial_rotary_factor ?? config.partial_rotary_factor ?? 1;
  if (partial !== 1) return 'Partial rotary embeddings are not supported on phones yet.';
  return null;
}

function inverseFrequencies(config, headDim) {
  const { theta, scaling, type } = ropeSettings(config);
  const half = headDim / 2;
  const inv = new Float64Array(half);
  for (let i = 0; i < half; i++) inv[i] = 1 / theta ** ((2 * i) / headDim);
  if (type === 'llama3') {
    const factor = scaling.factor, low = scaling.low_freq_factor, high = scaling.high_freq_factor;
    const original = scaling.original_max_position_embeddings;
    const lowWavelength = original / low, highWavelength = original / high;
    for (let i = 0; i < half; i++) {
      const wavelength = (2 * Math.PI) / inv[i];
      if (wavelength > lowWavelength) inv[i] = inv[i] / factor;
      else if (wavelength >= highWavelength) {
        const smooth = (original / wavelength - low) / (high - low);
        inv[i] = (1 - smooth) * (inv[i] / factor) + smooth * inv[i];
      }
    }
  }
  return inv;
}

/** y[t, out] = W[out, in] · x[t, in] (+ bias). Each weight row is read once for all T rows of x, and rows of x
 * go two at a time so each weight value loaded serves both. Every output keeps the same order of additions
 * (four running sums over j), so the answer does not depend on T. */
function linear(x, T, inSize, weight, outSize, bias, y) {
  const tail = inSize - (inSize % 4);
  for (let o = 0; o < outSize; o++) {
    const row = o * inSize;
    const b = bias ? bias[o] : 0;
    let t = 0;
    for (; t + 1 < T; t += 2) {
      const c0 = t * inSize, c1 = c0 + inSize;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
      for (let j = 0; j < tail; j += 4) {
        const w0 = weight[row + j], w1 = weight[row + j + 1], w2 = weight[row + j + 2], w3 = weight[row + j + 3];
        a0 += w0 * x[c0 + j]; a1 += w1 * x[c0 + j + 1]; a2 += w2 * x[c0 + j + 2]; a3 += w3 * x[c0 + j + 3];
        b0 += w0 * x[c1 + j]; b1 += w1 * x[c1 + j + 1]; b2 += w2 * x[c1 + j + 2]; b3 += w3 * x[c1 + j + 3];
      }
      for (let j = tail; j < inSize; j++) { a0 += weight[row + j] * x[c0 + j]; b0 += weight[row + j] * x[c1 + j]; }
      y[t * outSize + o] = a0 + a1 + a2 + a3 + b;
      y[(t + 1) * outSize + o] = b0 + b1 + b2 + b3 + b;
    }
    for (; t < T; t++) {
      const col = t * inSize;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let j = 0; j < tail; j += 4) {
        s0 += weight[row + j] * x[col + j];
        s1 += weight[row + j + 1] * x[col + j + 1];
        s2 += weight[row + j + 2] * x[col + j + 2];
        s3 += weight[row + j + 3] * x[col + j + 3];
      }
      for (let j = tail; j < inSize; j++) s0 += weight[row + j] * x[col + j];
      y[t * outSize + o] = s0 + s1 + s2 + s3 + b;
    }
  }
  return y;
}

function rmsNorm(x, T, size, weight, eps, out) {
  for (let t = 0; t < T; t++) {
    const base = t * size;
    let sum = 0;
    for (let i = 0; i < size; i++) sum += x[base + i] * x[base + i];
    const scale = 1 / Math.sqrt(sum / size + eps);
    for (let i = 0; i < size; i++) out[base + i] = weight[i] * Math.fround(x[base + i] * scale);
  }
  return out;
}

export class Llama {
  /**
   * @param {object} config  the model's config.json
   * @param {object} tensors {name: {shape, data}} from parseSafetensors (all shards merged)
   * @param {object} options {maxTokens}: the longest prompt + output this instance will hold
   */
  constructor(config, tensors, { maxTokens = 2048 } = {}) {
    const problem = unsupported(config);
    if (problem) throw new Error(problem);
    this.config = config;
    this.hidden = config.hidden_size;
    this.heads = config.num_attention_heads;
    this.kvHeads = config.num_key_value_heads ?? this.heads;
    this.headDim = config.head_dim ?? this.hidden / this.heads;
    this.inter = config.intermediate_size;
    this.vocab = config.vocab_size;
    this.eps = config.rms_norm_eps ?? 1e-6;
    this.maxTokens = Math.min(maxTokens, config.max_position_embeddings ?? maxTokens);
    const get = (name, required = true) => {
      const tensor = tensors[name];
      if (!tensor && required) throw new Error(`The model is missing ${name}.`);
      return tensor ? tensor.data : null;
    };
    this.embed = get('model.embed_tokens.weight');
    this.norm = get('model.norm.weight');
    this.head = get('lm_head.weight', false) || (config.tie_word_embeddings !== false ? this.embed : get('lm_head.weight'));
    if (this.embed.length !== this.vocab * this.hidden) throw new Error('Embedding size does not match the config.');
    this.layers = [];
    for (let i = 0; i < config.num_hidden_layers; i++) {
      const p = `model.layers.${i}.`;
      this.layers.push({
        inputNorm: get(p + 'input_layernorm.weight'), postNorm: get(p + 'post_attention_layernorm.weight'),
        q: get(p + 'self_attn.q_proj.weight'), k: get(p + 'self_attn.k_proj.weight'), v: get(p + 'self_attn.v_proj.weight'),
        o: get(p + 'self_attn.o_proj.weight'),
        qb: get(p + 'self_attn.q_proj.bias', false), kb: get(p + 'self_attn.k_proj.bias', false), vb: get(p + 'self_attn.v_proj.bias', false),
        ob: get(p + 'self_attn.o_proj.bias', false),
        gate: get(p + 'mlp.gate_proj.weight'), up: get(p + 'mlp.up_proj.weight'), down: get(p + 'mlp.down_proj.weight'),
        keys: new Float32Array(this.maxTokens * this.kvHeads * this.headDim),
        values: new Float32Array(this.maxTokens * this.kvHeads * this.headDim),
      });
    }
    this.inv = inverseFrequencies(config, this.headDim);
    this.position = 0;
  }

  static parameterCount(config) {
    const h = config.hidden_size, heads = config.num_attention_heads, kv = config.num_key_value_heads ?? heads;
    const d = config.head_dim ?? h / heads;
    let layer = h * heads * d * 2 + h * kv * d * 2 + 3 * h * config.intermediate_size + 2 * h;
    if ((config.architectures || [])[0] === 'Qwen2ForCausalLM' || config.attention_bias) {
      layer += heads * d + 2 * kv * d + (config.attention_bias ? h : 0); // q/k/v biases (and o with attention_bias)
    }
    return config.vocab_size * h * (config.tie_word_embeddings === false ? 2 : 1) + config.num_hidden_layers * layer + h;
  }

  reset() { this.position = 0; }

  rope(buffer, T, heads, start) {
    const d = this.headDim, half = d / 2;
    for (let t = 0; t < T; t++) {
      const pos = start + t;
      for (let i = 0; i < half; i++) {
        const angle = Math.fround(Math.fround(this.inv[i]) * pos);
        const cos = Math.fround(Math.cos(angle)), sin = Math.fround(Math.sin(angle));
        for (let h = 0; h < heads; h++) {
          const base = (t * heads + h) * d;
          const a = buffer[base + i], b = buffer[base + i + half];
          buffer[base + i] = a * cos - b * sin;
          buffer[base + i + half] = b * cos + a * sin;
        }
      }
    }
  }

  /** Run T new tokens; returns the logits of the last one (Float32Array of vocab size). */
  forward(tokens) {
    const T = tokens.length;
    const start = this.position;
    if (!T) throw new Error('No tokens to run.');
    if (start + T > this.maxTokens) throw new Error(`Prompt and output exceed ${this.maxTokens} tokens.`);
    const H = this.hidden, d = this.headDim, heads = this.heads, kvHeads = this.kvHeads, group = heads / kvHeads;
    const x = new Float32Array(T * H);
    for (let t = 0; t < T; t++) {
      const id = tokens[t];
      if (!(id >= 0 && id < this.vocab)) throw new Error(`Token ${id} is outside the vocabulary.`);
      x.set(this.embed.subarray(id * H, (id + 1) * H), t * H);
    }
    const normed = new Float32Array(T * H);
    const q = new Float32Array(T * heads * d), k = new Float32Array(T * kvHeads * d), v = new Float32Array(T * kvHeads * d);
    const attn = new Float32Array(T * heads * d), projected = new Float32Array(T * H);
    const gate = new Float32Array(T * this.inter), up = new Float32Array(T * this.inter);
    const scores = new Float64Array(start + T);
    const scale = 1 / Math.sqrt(d);
    for (const layer of this.layers) {
      rmsNorm(x, T, H, layer.inputNorm, this.eps, normed);
      linear(normed, T, H, layer.q, heads * d, layer.qb, q);
      linear(normed, T, H, layer.k, kvHeads * d, layer.kb, k);
      linear(normed, T, H, layer.v, kvHeads * d, layer.vb, v);
      this.rope(q, T, heads, start);
      this.rope(k, T, kvHeads, start);
      layer.keys.set(k, start * kvHeads * d);
      layer.values.set(v, start * kvHeads * d);
      for (let t = 0; t < T; t++) {
        const visible = start + t + 1;
        for (let h = 0; h < heads; h++) {
          const kh = Math.floor(h / group);
          const qBase = (t * heads + h) * d;
          let max = -Infinity;
          for (let p = 0; p < visible; p++) {
            const kBase = (p * kvHeads + kh) * d;
            let s = 0;
            for (let i = 0; i < d; i++) s += q[qBase + i] * layer.keys[kBase + i];
            s *= scale;
            scores[p] = s;
            if (s > max) max = s;
          }
          let total = 0;
          for (let p = 0; p < visible; p++) { scores[p] = Math.exp(scores[p] - max); total += scores[p]; }
          const out = attn.subarray(qBase, qBase + d);
          out.fill(0);
          for (let p = 0; p < visible; p++) {
            const w = scores[p] / total, vBase = (p * kvHeads + kh) * d;
            for (let i = 0; i < d; i++) out[i] += w * layer.values[vBase + i];
          }
        }
      }
      linear(attn, T, heads * d, layer.o, H, layer.ob, projected);
      for (let i = 0; i < x.length; i++) x[i] += projected[i];
      rmsNorm(x, T, H, layer.postNorm, this.eps, normed);
      linear(normed, T, H, layer.gate, this.inter, null, gate);
      linear(normed, T, H, layer.up, this.inter, null, up);
      for (let i = 0; i < gate.length; i++) { const g = gate[i]; gate[i] = (g / (1 + Math.exp(-g))) * up[i]; }
      linear(gate, T, this.inter, layer.down, H, null, projected);
      for (let i = 0; i < x.length; i++) x[i] += projected[i];
    }
    this.position = start + T;
    const last = new Float32Array(H);
    rmsNorm(x.subarray((T - 1) * H), 1, H, this.norm, this.eps, last);
    return linear(last, 1, H, this.head, this.vocab, null, new Float32Array(this.vocab));
  }

  /**
   * Greedy decoding, the same rule as the computer's own runtime: stop on an end token (not
   * returned) or after maxNew tokens. A generator that yields after every forward pass, so a
   * Web Worker can stay responsive between steps; returns {tokens, finish, seconds, promptTokens}.
   * shouldStop() is checked between steps; a stop returns finish 'paused' with what was made.
   */
  *steps(promptIds, maxNew, eosIds, { shouldStop = () => false, prefillChunk = 64 } = {}) {
    this.reset();
    const started = Date.now();
    const eos = new Set(eosIds);
    const done = (tokens, finish) => ({ tokens, finish, seconds: (Date.now() - started) / 1000, promptTokens: promptIds.length });
    let logits;
    for (let offset = 0; offset < promptIds.length; offset += prefillChunk) {
      if (shouldStop()) return done([], 'paused');
      logits = this.forward(promptIds.slice(offset, offset + prefillChunk));
      yield { phase: 'prompt', done: Math.min(promptIds.length, offset + prefillChunk), total: promptIds.length };
    }
    const out = [];
    for (let step = 0; step < maxNew; step++) {
      let best = 0, bestValue = -Infinity;
      for (let i = 0; i < logits.length; i++) {
        const value = logits[i];
        if (Number.isNaN(value)) throw new Error('The model produced non-finite logits.');
        if (value > bestValue) { bestValue = value; best = i; }
      }
      if (!Number.isFinite(bestValue)) throw new Error('The model produced non-finite logits.');
      if (eos.has(best)) return done(out, 'stop');
      out.push(best);
      if (step + 1 === maxNew) break;
      if (shouldStop()) return done(out, 'paused');
      logits = this.forward([best]);
      yield { phase: 'answer', done: out.length, total: maxNew };
    }
    return done(out, 'length');
  }

  /** steps() run to the end in one go. */
  generate(promptIds, maxNew, eosIds, options = {}) {
    const run = this.steps(promptIds, maxNew, eosIds, options);
    for (;;) {
      const next = run.next();
      if (next.done) return next.value;
    }
  }
}
