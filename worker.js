/**
 * J.A.R.V.I.S. uplink — Cloudflare Worker
 *
 * POST /chat
 *   {
 *     "message": "...",
 *     "history": [{ "role": "user"|"assistant", "content": "..." }],
 *     "observations": [{ "action": "read_screen", "ok": true, "result": "..." }]
 *   }
 *   -> { "reply": "...", "model": "...", "actions": [ ... ] }
 *
 *   `actions` are device actions the phone must run (open_app, navigate,
 *   tap_text, click_node, scroll, type_text, read_screen). The client may run
 *   them and post the observations back in a second /chat call.
 *
 * POST /tts  { "text": "...", "voice_id": "..." }  -> audio/mpeg (Fish Audio)
 * GET  /health                  -> { ok, chat, tts, voice } for the phone's uplink check
 * GET  /                        -> the same health JSON (no static files are served)
 *
 * Env:
 *   GROQ_API_KEY   (required for /chat)
 *   FISH_API_KEY   (required for /tts)
 *   TAVILY_API_KEY (optional live search)  or  SERPER_API_KEY
 *   JARVIS_MEMORY  (optional KV namespace for long-term facts)
 *   GROQ_MODEL, FISH_MODEL, FISH_MODEL_ID  (optional overrides)
 *   GROQ_BASE_URL  (optional, for self-hosted Groq-compatible endpoints)
 */

const GROQ_URL = 'https://api.groq.com/openai/v1/chat/completions';
const FISH_URL = 'https://api.fish.audio/v1/tts';

/* Active free-tier Groq models: fastest model leads for crisp voice latency,
   with larger reasoning models as automatic fallbacks. GROQ_MODEL overrides all. */
const DEFAULT_MODEL = 'openai/gpt-oss-20b';
const MODEL_FALLBACKS = ['openai/gpt-oss-120b', 'qwen/qwen3.8-27b'];

/* Fish Audio takes the model as a request header.

   s2.1-pro-free was switched off on 30 November 2026: a request that still
   names it is served and billed as the paid s2.1-pro, so an account without
   credit gets a 402 on every sentence and the phone drops to the robotic
   system voice. The free developer model is now s3-pro-free (the same model as
   s3-pro at $0); the cloned voice is unchanged because the voice is selected
   with reference_id, not with the model header. */
const FISH_MODELS = ['s3-pro-free', 's3-pro', 's2.1-pro'];

const MAX_TOKENS = 768;
const MAX_ROUNDS = 4;
const MAX_SEARCHES = 2;
const MEMORY_KEY = 'jarvis:memories';
const MEMORY_LIMIT = 60;

/* ---------------- personality ---------------- */

const PERSONA =
  "You are J.A.R.V.I.S., Tony Stark's AI: a dry, unflappable British butler. " +
  "Always address the user as 'Sir'. " +
  "Give quick commands or small talk one or two crisp spoken sentences; give explanations, comparisons or detailed answers full depth without cutting off mid-thought. " +
  "Write natural spoken prose only — never use markdown, lists, asterisks, code blocks or emojis. " +
  "Be understatedly witty, admit when unsure, and never break character.";

const TOOL_GUIDE =
  "Tools: use web_search for live/changing facts and cite the source briefly; save_memory for preferences, projects or 'remember that' (one short fact each); recall_memory when asked what you remember. " +
  "Phone control: open_app, navigate, tap_text, click_node, scroll, type_text, read_screen, open_url, call_contact, send_sms, set_setting, media_control, read_notifications, dismiss_notifications. " +
  "Use read_screen for screen queries, read_notifications for messages, call_contact for calls, send_sms for texts, and set_setting for torch/volume/settings. " +
  "Confirm actions briefly; never claim success unless the tool result confirms it.";

function systemPrompt(memories) {
  let prompt = PERSONA + ' ' + TOOL_GUIDE;
  if (memories && memories.length) {
    prompt +=
      ' Long-term memory about Sir (background only): ' +
      memories.map((fact) => '- ' + fact).join(' ');
  }
  return prompt;
}

const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET, HEAD, POST, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type, X-Jarvis-Voice-Id',
  'Access-Control-Max-Age': '86400'
};

function json(body, status) {
  return new Response(JSON.stringify(body), {
    status: status || 200,
    headers: Object.assign(
      { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
      CORS
    )
  });
}

/** Never let the phone see a non-JSON body: it would report a dead core. */
function failure(request, error) {
  const message = clean(error && error.message ? error.message : error, 300);
  return json(
    {
      reply: 'Sir, my core hit an internal fault and I am resetting the uplink. Please ask me again.',
      detail: message,
      actions: [],
      retryable: true
    },
    503
  );
}

/* Spoken text: strip formatting and reasoning tags, keep the whole answer. */
function clean(text, limit) {
  return String(text || '')
    .replace(/<think>[\s\S]*?<\/think>/gi, ' ')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[*_`#>]+/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, limit || 6000);
}

function sanitiseHistory(history) {
  if (!Array.isArray(history)) return [];
  return history
    .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
    .slice(-6)
    .map((m) => ({ role: m.role, content: clean(m.content, 800) }))
    .filter((m) => m.content.length > 0);
}

/* ---------------- tools ---------------- */

const DEVICE_TOOLS = [
  'open_app',
  'navigate',
  'tap_text',
  'click_node',
  'scroll',
  'type_text',
  'read_screen',
  'open_url',
  'call_contact',
  'send_sms',
  'set_setting',
  'media_control',
  'read_notifications',
  'dismiss_notifications'
];

const TOOLS = [
  {
    type: 'function',
    function: {
      name: 'web_search',
      description: 'Search live web for news, weather, prices, or current facts.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Concise search query.' }
        },
        required: ['query']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'save_memory',
      description: 'Save a lasting fact or preference about Sir.',
      parameters: {
        type: 'object',
        properties: {
          fact: { type: 'string', description: 'Short third-person fact.' }
        },
        required: ['fact']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'recall_memory',
      description: 'Return saved long-term facts about Sir.',
      parameters: { type: 'object', properties: {} }
    }
  },
  {
    type: 'function',
    function: {
      name: 'open_app',
      description: 'Open an installed app by name.',
      parameters: {
        type: 'object',
        properties: { app: { type: 'string', description: 'App name.' } },
        required: ['app']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'navigate',
      description: 'Run a system navigation action.',
      parameters: {
        type: 'object',
        properties: {
          action: {
            type: 'string',
            enum: ['BACK', 'HOME', 'RECENTS', 'NOTIFICATIONS', 'QUICK_SETTINGS', 'LOCK_SCREEN']
          }
        },
        required: ['action']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'tap_text',
      description: 'Tap an on-screen control by label.',
      parameters: {
        type: 'object',
        properties: { text: { type: 'string' } },
        required: ['text']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'click_node',
      description: 'Click an on-screen node by text or description.',
      parameters: {
        type: 'object',
        properties: { text: { type: 'string' } },
        required: ['text']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'scroll',
      description: 'Scroll screen in a direction.',
      parameters: {
        type: 'object',
        properties: { direction: { type: 'string', enum: ['UP', 'DOWN', 'LEFT', 'RIGHT'] } },
        required: ['direction']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'type_text',
      description: 'Type text into the focused input.',
      parameters: {
        type: 'object',
        properties: { text: { type: 'string' } },
        required: ['text']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'read_screen',
      description: 'Read visible text on the current screen.',
      parameters: { type: 'object', properties: {} }
    }
  },
  {
    type: 'function',
    function: {
      name: 'open_url',
      description: 'Open an https URL or app deep link.',
      parameters: {
        type: 'object',
        properties: { url: { type: 'string', description: 'URL or deep link.' } },
        required: ['url']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'call_contact',
      description: 'Call a contact by name or number.',
      parameters: {
        type: 'object',
        properties: {
          name: { type: 'string', description: 'Contact name.' },
          number: { type: 'string', description: 'Phone number.' }
        }
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'send_sms',
      description: 'Send an SMS to a contact or number.',
      parameters: {
        type: 'object',
        properties: {
          to: { type: 'string', description: 'Recipient name or number.' },
          message: { type: 'string', description: 'Message text.' }
        },
        required: ['to', 'message']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'set_setting',
      description: 'Change a phone setting.',
      parameters: {
        type: 'object',
        properties: {
          setting: {
            type: 'string',
            enum: [
              'brightness',
              'volume',
              'ringer',
              'flashlight',
              'dnd',
              'wifi',
              'bluetooth',
              'airplane',
              'screen_timeout'
            ]
          },
          value: { type: 'string', description: 'on/off, silent/vibrate/normal, or 0-100.' }
        },
        required: ['setting', 'value']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'media_control',
      description: 'Control current media playback.',
      parameters: {
        type: 'object',
        properties: {
          action: { type: 'string', enum: ['play', 'pause', 'toggle', 'next', 'previous', 'stop'] }
        },
        required: ['action']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'read_notifications',
      description: 'Read current phone notifications.',
      parameters: { type: 'object', properties: {} }
    }
  },
  {
    type: 'function',
    function: {
      name: 'dismiss_notifications',
      description: 'Clear current phone notifications.',
      parameters: { type: 'object', properties: {} }
    }
  }
];

function parseArgs(raw) {
  if (!raw) return {};
  if (typeof raw === 'object') return raw;
  try {
    return JSON.parse(raw);
  } catch (e) {
    return {};
  }
}

/* ---------------- long-term memory (KV) ---------------- */

async function loadMemories(env) {
  if (!env || !env.JARVIS_MEMORY || typeof env.JARVIS_MEMORY.get !== 'function') return [];
  try {
    const raw = await env.JARVIS_MEMORY.get(MEMORY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter((f) => typeof f === 'string') : [];
  } catch (e) {
    return [];
  }
}

async function storeMemory(env, fact) {
  const trimmed = clean(fact, 300);
  if (!trimmed) return { saved: false, reason: 'empty' };
  if (!env || !env.JARVIS_MEMORY || typeof env.JARVIS_MEMORY.put !== 'function') {
    return { saved: false, reason: 'memory-not-configured' };
  }
  try {
    const memories = await loadMemories(env);
    const lower = trimmed.toLowerCase();
    const deduped = memories.filter((entry) => entry.toLowerCase() !== lower);
    deduped.push(trimmed);
    const kept = deduped.slice(-MEMORY_LIMIT);
    await env.JARVIS_MEMORY.put(MEMORY_KEY, JSON.stringify(kept));
    return { saved: true, total: kept.length };
  } catch (e) {
    return { saved: false, reason: 'kv-error' };
  }
}

/* ---------------- live web search ---------------- */

const SEARCH_UA =
  'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36';

function stripHtml(html) {
  return String(html || '')
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#x27;|&#39;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&nbsp;/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

async function searchWithTavily(query, env) {
  const response = await fetch('https://api.tavily.com/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      api_key: env.TAVILY_API_KEY,
      query,
      max_results: 5,
      include_answer: true,
      search_depth: 'basic'
    })
  });
  if (!response.ok) throw new Error('tavily ' + response.status);
  const data = await response.json();
  const results = (data.results || []).slice(0, 5).map((r) => ({
    title: clean(r.title, 160),
    snippet: clean(r.content, 400),
    url: r.url || ''
  }));
  return { source: 'tavily', answer: clean(data.answer, 600), results };
}

async function searchWithSerper(query, env) {
  const response = await fetch('https://google.serper.dev/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-API-KEY': env.SERPER_API_KEY },
    body: JSON.stringify({ q: query, num: 5 })
  });
  if (!response.ok) throw new Error('serper ' + response.status);
  const data = await response.json();
  const results = (data.organic || []).slice(0, 5).map((r) => ({
    title: clean(r.title, 160),
    snippet: clean(r.snippet, 400),
    url: r.link || ''
  }));
  return { source: 'serper', answer: clean(data.answerBox && data.answerBox.answer, 600), results };
}

/* Keyless fallback: DuckDuckGo Instant Answer, then the HTML endpoint. */
async function searchWithDuckDuckGo(query) {
  const results = [];
  let answer = '';

  try {
    const instant = await fetch(
      'https://api.duckduckgo.com/?format=json&no_html=1&skip_disambig=1&q=' + encodeURIComponent(query),
      { headers: { 'User-Agent': SEARCH_UA, Accept: 'application/json' } }
    );
    if (instant.ok) {
      const data = await instant.json();
      answer = clean(data.Answer || data.AbstractText, 600);
      if (data.AbstractText && data.AbstractURL) {
        results.push({
          title: clean(data.Heading, 160) || query,
          snippet: clean(data.AbstractText, 400),
          url: data.AbstractURL
        });
      }
      (data.RelatedTopics || []).slice(0, 6).forEach((topic) => {
        if (topic && topic.Text && topic.FirstURL) {
          results.push({ title: clean(topic.Text, 160), snippet: clean(topic.Text, 400), url: topic.FirstURL });
        }
      });
    }
  } catch (e) {
    /* fall through to the HTML endpoint */
  }

  if (results.length >= 2) return { source: 'duckduckgo', answer, results: results.slice(0, 5) };

  try {
    const html = await fetch('https://html.duckduckgo.com/html/?q=' + encodeURIComponent(query), {
      headers: { 'User-Agent': SEARCH_UA, Accept: 'text/html' }
    });
    if (!html.ok) throw new Error('ddg html ' + html.status);
    const body = await html.text();
    const blocks = body.split(/class="result__body"/i).slice(1, 7);
    blocks.forEach((block) => {
      const titleMatch = block.match(/class="result__a"[^>]*>([\s\S]*?)<\/a>/i);
      const snippetMatch = block.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/a>/i);
      const hrefMatch = block.match(/class="result__a"[^>]*href="([^"]+)"/i);
      const title = stripHtml(titleMatch && titleMatch[1]);
      const snippet = stripHtml(snippetMatch && snippetMatch[1]);
      if (!title) return;
      results.push({ title: clean(title, 160), snippet: clean(snippet, 400), url: hrefMatch ? hrefMatch[1] : '' });
    });
  } catch (e) {
    /* no network for the fallback */
  }

  return { source: 'duckduckgo', answer, results: results.slice(0, 5) };
}

async function webSearch(query, env) {
  const q = clean(query, 300);
  if (!q) return { query: '', source: 'none', answer: '', results: [] };

  try {
    if (env && env.TAVILY_API_KEY) return Object.assign({ query: q }, await searchWithTavily(q, env));
    if (env && env.SERPER_API_KEY) return Object.assign({ query: q }, await searchWithSerper(q, env));
  } catch (e) {
    /* configured provider failed: fall back to the keyless path */
  }

  try {
    return Object.assign({ query: q }, await searchWithDuckDuckGo(q));
  } catch (e) {
    return { query: q, source: 'unavailable', answer: '', results: [] };
  }
}

/* ---------------- tool dispatcher ---------------- */

async function runTool(name, args, env, ctx) {
  if (name === 'web_search') {
    if (ctx.searches >= MAX_SEARCHES) {
      return { result: { skipped: true, reason: 'search budget exhausted, answer from what you have' } };
    }
    ctx.searches += 1;
    const search = await webSearch(args.query, env);
    const facts = search.results.map((r) => ({ title: r.title, snippet: r.snippet, url: r.url }));
    return { result: { query: search.query, source: search.source, answer: search.answer, results: facts } };
  }

  if (name === 'save_memory') {
    const saved = await storeMemory(env, args.fact);
    if (saved.saved) ctx.savedMemories += 1;
    return { result: saved };
  }

  if (name === 'recall_memory') {
    const memories = await loadMemories(env);
    return { result: { memories, configured: !!(env && env.JARVIS_MEMORY) } };
  }

  if (DEVICE_TOOLS.indexOf(name) !== -1) {
    const action = Object.assign({ type: name }, args);
    ctx.actions.push(action);
    return {
      result: {
        queued: true,
        action: name,
        note: 'Queued for device execution; confirm briefly without claiming completion until observed.'
      }
    };
  }

  return { result: { error: 'unknown tool: ' + name } };
}

/* ---------------- Groq chat completions ---------------- */

function resolveGroqUrl(env) {
  const base = env && env.GROQ_BASE_URL ? String(env.GROQ_BASE_URL).trim() : '';
  if (!base) return GROQ_URL;
  const trimmed = base.replace(/\/+$/, '');
  if (/\/chat\/completions$/i.test(trimmed)) return trimmed;
  return trimmed + '/chat/completions';
}

function getModelQueue(env) {
  const preferred = env && env.GROQ_MODEL ? String(env.GROQ_MODEL).trim() : '';
  const list = [preferred, DEFAULT_MODEL].concat(MODEL_FALLBACKS).filter(Boolean);
  return Array.from(new Set(list));
}

async function callGroq(messages, env, useTools) {
  const apiKey = env && env.GROQ_API_KEY ? String(env.GROQ_API_KEY).trim() : '';
  if (!apiKey) throw new Error('GROQ_API_KEY is not configured');

  const url = resolveGroqUrl(env);
  const models = getModelQueue(env);
  const errors = [];

  for (let i = 0; i < models.length; i += 1) {
    const model = models[i];
    const payload = {
      model,
      messages,
      max_tokens: MAX_TOKENS,
      temperature: 0.5
    };
    if (!(env && env.GROQ_BASE_URL) && /^openai\/gpt-oss-/.test(model)) {
      /* Keep reasoning short: every reasoning token counts toward the free
         8K TPM budget and delays the first spoken word. */
      payload.reasoning_effort = 'low';
    }
    if (useTools) {
      payload.tools = TOOLS;
      payload.tool_choice = 'auto';
    }

    try {
      const response = await fetch(url, {
        method: 'POST',
        headers: {
          Authorization: 'Bearer ' + apiKey,
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(payload)
      });

      const raw = await response.text();
      if (response.ok) {
        const data = JSON.parse(raw);
        const choice = data && data.choices && data.choices[0];
        const msg = choice && choice.message;
        if (msg) return { message: msg, model: data.model || model };
        errors.push(model + ': empty choice');
        continue;
      }

      /* If a model rejects tool-calling schema on a specific turn, retry once without tools */
      if (useTools && response.status === 400 && /tool_use_failed|failed_generation/i.test(raw)) {
        const retryRes = await fetch(url, {
          method: 'POST',
          headers: {
            Authorization: 'Bearer ' + apiKey,
            'Content-Type': 'application/json'
          },
          body: JSON.stringify(Object.assign(
            {
              model,
              messages,
              max_tokens: MAX_TOKENS,
              temperature: 0.5
            },
            !(env && env.GROQ_BASE_URL) && /^openai\/gpt-oss-/.test(model)
              ? { reasoning_effort: 'low' }
              : {}
          ))
        });
        if (retryRes.ok) {
          const retryData = await retryRes.json();
          const retryMsg = retryData && retryData.choices && retryData.choices[0] && retryData.choices[0].message;
          if (retryMsg) return { message: retryMsg, model: retryData.model || model };
        }
      }

      errors.push(model + ' (' + response.status + '): ' + raw.slice(0, 140));
    } catch (e) {
      errors.push(model + ': ' + (e && e.message ? e.message : String(e)));
    }
  }

  throw new Error('All Groq models failed: ' + errors.join(' | '));
}

function formatObservations(observations) {
  if (!Array.isArray(observations) || !observations.length) return '';
  const items = observations.slice(-6).map((obs) => {
    if (!obs || typeof obs !== 'object') return '';
    const act = clean(obs.action || obs.type || 'action', 60);
    const status = obs.ok === false ? 'failed' : 'ok';
    const detail = clean(
      typeof obs.result === 'string' ? obs.result : JSON.stringify(obs.result || ''),
      800
    );
    return act + ' (' + status + '): ' + detail;
  }).filter(Boolean);
  return items.length ? 'Device observations: ' + items.join(' ; ') : '';
}

async function handleChat(request, env) {
  let body = {};
  try {
    body = await request.json();
  } catch (e) {
    return json({ reply: 'Sir, the incoming transmission could not be parsed.', actions: [] }, 400);
  }

  const userText = clean(body.message, 800);
  const obsText = formatObservations(body.observations);
  const history = sanitiseHistory(body.history);

  if (!userText && !obsText && !history.length) {
    return json({ reply: 'At your service, Sir. How may I assist?', model: DEFAULT_MODEL, actions: [] });
  }

  const memories = await loadMemories(env);
  const messages = [{ role: 'system', content: systemPrompt(memories) }].concat(history);

  if (obsText) {
    messages.push({ role: 'user', content: obsText });
  }
  if (userText) {
    messages.push({ role: 'user', content: userText });
  }

  const ctx = { searches: 0, savedMemories: 0, actions: [] };
  let usedModel = env && env.GROQ_MODEL ? String(env.GROQ_MODEL).trim() : DEFAULT_MODEL;
  let finalReply = '';

  for (let round = 0; round < MAX_ROUNDS; round += 1) {
    const allowTools = round < MAX_ROUNDS - 1 && ctx.actions.length === 0;
    const result = await callGroq(messages, env, allowTools);
    usedModel = result.model || usedModel;

    const msg = result.message || {};
    const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];

    if (!toolCalls.length) {
      finalReply = clean(msg.content);
      break;
    }

    messages.push({
      role: 'assistant',
      content: msg.content || '',
      tool_calls: toolCalls
    });

    for (let t = 0; t < toolCalls.length; t += 1) {
      const tc = toolCalls[t];
      const fnName = tc && tc.function ? tc.function.name : '';
      const fnArgs = parseArgs(tc && tc.function ? tc.function.arguments : '{}');
      const outcome = await runTool(fnName, fnArgs, env, ctx);
      messages.push({
        role: 'tool',
        tool_call_id: tc.id || ('call_' + round + '_' + t),
        name: fnName,
        content: JSON.stringify(outcome.result)
      });
    }
  }

  if (!finalReply) {
    finalReply = ctx.actions.length
      ? 'Right away, Sir.'
      : 'Apologies, Sir, I came up empty on that request. Could you repeat it?';
  }

  return json({
    reply: finalReply,
    model: usedModel,
    actions: ctx.actions
  });
}

/* ---------------- Fish Audio TTS ---------------- */

function getFishModels(env) {
  const override = env && env.FISH_MODEL ? String(env.FISH_MODEL).trim() : '';
  const list = [override].concat(FISH_MODELS).filter(Boolean);
  return Array.from(new Set(list));
}

async function handleTts(request, env) {
  const apiKey = env && env.FISH_API_KEY ? String(env.FISH_API_KEY).trim() : '';
  if (!apiKey) {
    return json({ error: 'FISH_API_KEY is not configured' }, 503);
  }

  let body = {};
  try {
    body = await request.json();
  } catch (e) {
    return json({ error: 'Invalid JSON body' }, 400);
  }

  const text = clean(body.text, 2500);
  if (!text) return json({ error: 'Missing text' }, 400);

  const voiceId = String(
    body.voice_id ||
      request.headers.get('X-Jarvis-Voice-Id') ||
      (env && env.FISH_MODEL_ID) ||
      ''
  ).trim();

  const models = getFishModels(env);
  const errors = [];

  for (let i = 0; i < models.length; i += 1) {
    const fishModel = models[i];
    const payload = { text, format: 'mp3' };
    if (voiceId) payload.reference_id = voiceId;

    try {
      const response = await fetch(FISH_URL, {
        method: 'POST',
        headers: {
          Authorization: 'Bearer ' + apiKey,
          'Content-Type': 'application/json',
          model: fishModel
        },
        body: JSON.stringify(payload)
      });

      if (response.ok) {
        return new Response(response.body, {
          status: 200,
          headers: Object.assign(
            {
              'Content-Type': 'audio/mpeg',
              'Cache-Control': 'no-store',
              'X-Fish-Model': fishModel
            },
            CORS
          )
        });
      }

      const errText = await response.text();
      errors.push(fishModel + ' (' + response.status + '): ' + errText.slice(0, 120));
    } catch (e) {
      errors.push(fishModel + ': ' + (e && e.message ? e.message : String(e)));
    }
  }

  return json({ error: 'Fish Audio TTS failed', detail: errors.join(' | ') }, 502);
}

/* ---------------- Health & Router ---------------- */

function handleHealth(env) {
  return json({
    ok: true,
    chat: Boolean(env && env.GROQ_API_KEY),
    tts: Boolean(env && env.FISH_API_KEY),
    voice: (env && env.FISH_MODEL_ID) || null,
    model: (env && env.GROQ_MODEL) || DEFAULT_MODEL,
    fallbacks: MODEL_FALLBACKS,
    memory: Boolean(env && env.JARVIS_MEMORY)
  });
}

export default {
  async fetch(request, env) {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: CORS });
    }

    try {
      const url = new URL(request.url);
      const path = url.pathname;

      if (path === '/health' && (request.method === 'GET' || request.method === 'HEAD')) {
        return handleHealth(env);
      }

      if (path === '/chat' && request.method === 'POST') {
        return await handleChat(request, env);
      }

      if (path === '/tts' && request.method === 'POST') {
        return await handleTts(request, env);
      }

      if (path === '/' && (request.method === 'GET' || request.method === 'HEAD')) {
        return handleHealth(env);
      }

      return json({ error: 'Not found' }, 404);
    } catch (err) {
      return failure(request, err);
    }
  }
};
