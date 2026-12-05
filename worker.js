/**
 * Claude mobile backend — Cloudflare Worker (ES module).
 *
 * Request contract (what www/index.html sends):
 *   POST /
 *   {
 *     messages: [{role:'system'|'user'|'assistant', content:string}],
 *     mode: 'chat' | 'code',
 *     provider: 'auto'|'nvidia'|'groq'|'gemini',   // provider the user selected
 *     model:    'auto'|'nvidia'|'groq'|'gemini',   // kept for backward compatibility
 *     modelId:  'deepseek-ai/deepseek-v4.1-flash'|null, // exact model id, or null for the provider default
 *     fallbackOrder: ['nvidia','groq','gemini'],   // user's provider priority
 *     agentStep: number,
 *     webSearch: boolean,
 *     role?: 'planner'|'coder'
 *   }
 *
 * Response:
 *   { reply, provider, modelId, fallback, attempts:[{provider,model,status,reason}] }
 *
 * Model rules:
 *   - The provider and model the client selected are used exactly. Nothing in this
 *     file inspects `mode`, `role` or `agentStep` to swap models: there is no coding,
 *     "fast task" or title-generation override.
 *   - On failure / rate limit / timeout, the next model in the SAME provider key is
 *     tried first. Only when that provider's whole chain is exhausted does the
 *     request move to the next provider in the user's fallback priority.
 */

const PROVIDERS = {
  nvidia: {
    label: 'NVIDIA',
    kind: 'openai',
    endpoint: 'https://integrate.api.nvidia.com/v1/chat/completions',
    keys: ['NVIDIA_API_KEY', 'NVIDIA_NIM_API_KEY'],
    models: [
      'deepseek-ai/deepseek-v4.1-flash',
      'nvidia/nemotron-3.5-super-vl-120b-a12b',
      'nvidia/nemotron-3.5-lightning-30b-a3b',
      'meta/llama-3.3-70b-instruct'
    ]
  },
  groq: {
    label: 'Groq',
    kind: 'openai',
    endpoint: 'https://api.groq.com/openai/v1/chat/completions',
    keys: ['GROQ_API_KEY'],
    models: [
      'llama-3.3-70b-versatile',
      'llama-3.1-8b-instant',
      'gemma2-9b-it'
    ]
  },
  gemini: {
    label: 'Gemini',
    kind: 'gemini',
    endpoint: 'https://generativelanguage.googleapis.com/v1beta/models',
    keys: ['GEMINI_API_KEY', 'GOOGLE_API_KEY'],
    models: [
      'gemini-2.5-flash',
      'gemini-2.0-flash',
      'gemini-1.5-flash'
    ]
  }
};

const PROVIDER_ORDER = ['nvidia', 'groq', 'gemini'];
const DEFAULT_PROVIDER = 'nvidia';
const TIMEOUT_MS = 20000;

const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type, Authorization',
  'Access-Control-Max-Age': '86400'
};

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', ...CORS }
  });

/* ---------------------------------------------------------------- helpers */

const isProviderKey = (v) => typeof v === 'string' && Object.prototype.hasOwnProperty.call(PROVIDERS, v.trim().toLowerCase());

function normalizeProvider(v) {
  if (!v) return '';
  const k = String(v).trim().toLowerCase();
  if (PROVIDERS[k]) return k;
  if (k === 'nim' || k === 'nvidia-nim' || k === 'nvidia_nim' || k === 'nvidia nim') return 'nvidia';
  if (k === 'google' || k === 'google-ai' || k === 'googleai' || k === 'google_ai') return 'gemini';
  return '';
}

/** Best-effort provider guess for a raw model id. */
function providerForModel(id) {
  const low = String(id || '').toLowerCase();
  if (!low) return '';
  for (const key of PROVIDER_ORDER) {
    if (PROVIDERS[key].models.some((m) => m.toLowerCase() === low)) return key;
  }
  if (low.startsWith('gemini')) return 'gemini';
  if (low.startsWith('deepseek-ai/') || low.startsWith('nvidia/') || low.startsWith('meta/')) return 'nvidia';
  if (low.includes('llama') || low.includes('mixtral') || low.includes('gemma')) return 'groq';
  return '';
}

const looksLikeModelId = (v) =>
  typeof v === 'string' && v.trim() !== '' && !isProviderKey(v) &&
  (v.includes('/') || /^gemini-/i.test(v.trim()) || /llama|mixtral|gemma|nemotron|deepseek/i.test(v));

function keyFor(env, cfg) {
  for (const name of cfg.keys) {
    const v = env && env[name];
    if (typeof v === 'string' && v.trim()) return { key: v.trim(), envName: name };
  }
  return null;
}

/** Ordered, de-duplicated provider list: selected provider first, then the user's priority. */
function providerOrder(selected, fallbackOrder) {
  const order = [];
  const push = (k) => {
    const p = normalizeProvider(k);
    if (p && !order.includes(p)) order.push(p);
  };
  if (selected) push(selected);
  if (Array.isArray(fallbackOrder)) fallbackOrder.forEach(push);
  PROVIDER_ORDER.forEach(push);
  return order;
}

/** Flat attempt plan: [{provider, model, key, envName}] — same-key models first. */
function buildPlan(body, env) {
  const provider =
    normalizeProvider(body.provider) ||
    normalizeProvider(body.model) ||
    (looksLikeModelId(body.modelId) ? '' : '') ||
    (looksLikeModelId(body.model) ? providerForModel(body.model) : '');

  let explicitId = '';
  if (looksLikeModelId(body.modelId)) explicitId = String(body.modelId).trim();
  else if (looksLikeModelId(body.model)) explicitId = String(body.model).trim();
  if (explicitId && !provider) provider = providerForModel(explicitId) || DEFAULT_PROVIDER;

  const order = providerOrder(provider, body.fallbackOrder);
  const plan = [];
  let first = true;

  for (const p of order) {
    const cfg = PROVIDERS[p];
    const credentials = keyFor(env, cfg);
    if (!credentials) continue;
    let chain = cfg.models.slice();
    if (first && explicitId) chain = [explicitId, ...chain.filter((m) => m !== explicitId)];
    // `first` is only true for the provider the user actually picked, so the exact
    // selected model leads its own chain and nothing else inherits it.
    first = false;
    for (const model of chain) {
      plan.push({ provider: p, model, key: credentials.key, envName: credentials.envName });
    }
  }
  return { plan, provider: provider || DEFAULT_PROVIDER, explicitId: explicitId || null };
}

function normalizeMessages(raw) {
  const out = [];
  for (const m of Array.isArray(raw) ? raw : []) {
    if (!m || typeof m !== 'object') continue;
    let content = m.content;
    if (Array.isArray(content)) {
      content = content.map((part) => (typeof part === 'string' ? part : part && typeof part.text === 'string' ? part.text : '')).join('');
    }
    if (typeof content !== 'string' || !content.trim()) continue;
    const role = m.role === 'assistant' || m.role === 'system' ? m.role : 'user';
    out.push({ role, content });
  }
  return out;
}

const temperatureFor = (mode) => (mode === 'code' ? 0.2 : 0.7);
const maxTokensFor = (mode) => (mode === 'code' ? 4096 : 2048);

function readReply(data) {
  const choice = data && data.choices && data.choices[0];
  const msg = choice && choice.message;
  if (!msg) return '';
  if (typeof msg.content === 'string') return msg.content;
  if (Array.isArray(msg.content)) {
    return msg.content.map((p) => (typeof p === 'string' ? p : p && typeof p.text === 'string' ? p.text : '')).join('');
  }
  return '';
}

function errorText(data, fallbackText) {
  if (!data) return fallbackText;
  const e = data.error;
  if (typeof e === 'string') return e;
  if (e && typeof e.message === 'string') return e.message;
  if (typeof data.message === 'string') return data.message;
  return fallbackText;
}

/* ------------------------------------------------------------ providers */

async function callOpenAICompatible(cfg, key, model, messages, mode, signal) {
  const res = await fetch(cfg.endpoint, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${key}`,
      Accept: 'application/json',
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      model,
      messages,
      temperature: temperatureFor(mode),
      max_tokens: maxTokensFor(mode),
      top_p: 0.95,
      stream: false
    }),
    signal
  });

  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = null; }

  if (!res.ok) {
    return {
      ok: false,
      status: res.status,
      reason: res.status === 429 ? 'rate_limited' : res.status >= 500 ? 'provider_error' : 'http_error',
      detail: errorText(data, text.slice(0, 300))
    };
  }
  const reply = readReply(data);
  if (!reply.trim()) return { ok: false, status: res.status, reason: 'empty_reply', detail: 'Model returned no text.' };
  return { ok: true, reply };
}

async function callGemini(cfg, key, model, messages, mode, signal) {
  const system = messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n\n');
  const contents = [];
  for (const m of messages) {
    if (m.role === 'system') continue;
    const role = m.role === 'assistant' ? 'model' : 'user';
    const last = contents[contents.length - 1];
    if (last && last.role === role) last.parts[0].text += '\n\n' + m.content;
    else contents.push({ role, parts: [{ text: m.content }] });
  }
  if (!contents.length) contents.push({ role: 'user', parts: [{ text: 'Hello' }] });

  const payload = {
    contents,
    generationConfig: { temperature: temperatureFor(mode), maxOutputTokens: maxTokensFor(mode) }
  };
  if (system.trim()) payload.systemInstruction = { parts: [{ text: system }] };

  const url = `${cfg.endpoint}/${encodeURIComponent(model)}:generateContent`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
    body: JSON.stringify(payload),
    signal
  });

  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = null; }

  if (!res.ok) {
    return {
      ok: false,
      status: res.status,
      reason: res.status === 429 ? 'rate_limited' : res.status >= 500 ? 'provider_error' : 'http_error',
      detail: errorText(data, text.slice(0, 300))
    };
  }
  const cand = data && data.candidates && data.candidates[0];
  const parts = (cand && cand.content && cand.content.parts) || [];
  const reply = parts.map((p) => (typeof p.text === 'string' ? p.text : '')).join('');
  if (!reply.trim()) {
    const blocked = data && data.promptFeedback && data.promptFeedback.blockReason;
    return { ok: false, status: res.status, reason: blocked ? 'blocked' : 'empty_reply', detail: blocked || 'Model returned no text.' };
  }
  return { ok: true, reply };
}

async function attempt(step, messages, mode) {
  const cfg = PROVIDERS[step.provider];
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, TIMEOUT_MS);
  try {
    const fn = cfg.kind === 'gemini' ? callGemini : callOpenAICompatible;
    return await fn(cfg, step.key, step.model, messages, mode, controller.signal);
  } catch (err) {
    const aborted = timedOut || (err && err.name === 'AbortError');
    return {
      ok: false,
      status: 0,
      reason: aborted ? 'timeout' : 'network',
      detail: aborted ? `No response in ${TIMEOUT_MS / 1000}s` : (err && err.message) || String(err)
    };
  } finally {
    clearTimeout(timer);
  }
}

/* --------------------------------------------------------------- routes */

export default {
  async fetch(request, env) {
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: CORS });

    const url = new URL(request.url);
    if (url.pathname.replace(/\/+$/, '').endsWith('/health')) {
      return json({
        ok: true,
        defaultProvider: DEFAULT_PROVIDER,
        providers: PROVIDER_ORDER.map((p) => ({
          provider: p,
          configured: Boolean(keyFor(env, PROVIDERS[p])),
          models: PROVIDERS[p].models
        }))
      });
    }

    if (request.method !== 'POST') return json({ error: 'Use POST with a JSON body.' }, 405);

    let body;
    try {
      body = await request.json();
    } catch {
      return json({ error: 'Body must be JSON.' }, 400);
    }
    if (!body || typeof body !== 'object') return json({ error: 'Body must be a JSON object.' }, 400);

    const messages = normalizeMessages(body.messages);
    if (!messages.length) return json({ error: 'No messages provided.' }, 400);

    const mode = body.mode === 'code' ? 'code' : 'chat';
    const { plan, provider: requestedProvider, explicitId } = buildPlan(body, env);

    if (!plan.length) {
      return json({
        error: 'No API keys configured on the Worker. Set NVIDIA_API_KEY (or GROQ_API_KEY / GEMINI_API_KEY) as a secret, then redeploy.',
        requested: { provider: requestedProvider, modelId: explicitId }
      }, 500);
    }

    const attempts = [];
    const deadKeys = new Set();
    for (const step of plan) {
      if (deadKeys.has(step.provider)) continue;
      const result = await attempt(step, messages, mode);
      if (result.ok) {
        return json({
          reply: result.reply,
          provider: step.provider,
          modelId: step.model,
          fallback: attempts.length > 0,
          requested: { provider: requestedProvider, modelId: explicitId },
          attempts
        });
      }
      attempts.push({
        provider: step.provider,
        model: step.model,
        status: result.status,
        reason: result.reason,
        detail: String(result.detail || '').slice(0, 300)
      });
      // A missing/invalid key fails identically for every model on that key:
      // skip the rest of this provider's chain (not the later providers) instead
      // of burning four timeouts on a dead key.
      if (result.status === 401 || result.status === 403) deadKeys.add(step.provider);
    }

    const last = attempts[attempts.length - 1] || {};
    return json({
      error: `All ${attempts.length} model attempt(s) failed. Last: ${last.provider || 'unknown'} / ${last.model || ''} — ${last.reason || 'error'}`,
      requested: { provider: requestedProvider, modelId: explicitId },
      attempts
    }, 502);
  }
};
