// The phone helper page (experimental): pair with a computer, then run its evaluation cases while charging.
import { COOL_DOWN_MS, WEAK_CHARGER_MS, DrainWatch, HeatWatch, caseSpeed, decide } from './policy.js';

const STRINGS = {
  en: {
    title: 'Phone helper', subtitle: 'Runs evaluation cases for your ModelAnvil computer while this phone charges.',
    pairTitle: 'Pair this phone', pairHelp: 'On your computer, open Infrastructure › Phones and choose Add a phone. Type the code it shows.',
    code: 'Pairing code', name: 'Name for this phone', pair: 'Pair', pairing: 'Pairing…',
    ready: 'Working', waitingWork: 'Waiting for work', downloading: 'Getting the model', running: 'Running a case',
    stopped: 'Stopped for now', hidden: 'Keep this page open on screen', confirm_plugged: 'Plug this phone in',
    not_charging: 'Waiting for the charger', charging_up: 'Charging first', charger_weak: 'Resting: the battery fell while plugged in',
    cooling: 'Resting to cool down', unsupported: 'This browser cannot run models',
    helpConfirm: 'This browser cannot tell if the phone is charging. Turn this on only while it is plugged in.',
    confirmLabel: 'This phone is plugged in', helpCharging: 'It works only while charging and above {n}% battery.',
    battery: 'Battery', charging: 'charging', onBattery: 'on battery', speed: 'Speed', casesDone: 'Cases done',
    model: 'Model', none: '—', perSecond: '{n} tokens/s', start: 'Start again', stop: 'Stop for now', night: 'Dim the screen',
    nightHelp: 'Tap anywhere to wake', unpair: 'Unpair this phone', unpaired: 'This phone is no longer paired.',
    awake: 'Screen stays on while working', awakeNo: 'This browser may turn the screen off; keep it awake in settings.',
    restsUntil: 'Back to work at {t}', error: 'Something went wrong: {m}', offline: 'Cannot reach your computer. Retrying…',
    unsupportedHelp: 'Use a recent Chrome, Edge, Firefox or Safari. The page needs Web Workers and secure crypto.',
  },
  he: {
    title: 'עוזר בטלפון', subtitle: 'מריץ מקרי הערכה עבור המחשב שלך עם ModelAnvil בזמן שהטלפון בטעינה.',
    pairTitle: 'צימוד הטלפון', pairHelp: 'במחשב, פתח תשתית › טלפונים ובחר הוספת טלפון. הקלד את הקוד שמוצג.',
    code: 'קוד צימוד', name: 'שם לטלפון הזה', pair: 'צימוד', pairing: 'מצמד…',
    ready: 'עובד', waitingWork: 'ממתין לעבודה', downloading: 'מוריד את המודל', running: 'מריץ מקרה',
    stopped: 'עצור כרגע', hidden: 'השאר את הדף פתוח על המסך', confirm_plugged: 'חבר את הטלפון למטען',
    not_charging: 'ממתין למטען', charging_up: 'טוען קודם', charger_weak: 'במנוחה: הסוללה ירדה בזמן טעינה',
    cooling: 'במנוחה לקירור', unsupported: 'הדפדפן הזה לא יכול להריץ מודלים',
    helpConfirm: 'הדפדפן הזה לא יודע אם הטלפון בטעינה. הפעל רק כשהוא מחובר למטען.',
    confirmLabel: 'הטלפון מחובר למטען', helpCharging: 'עובד רק בזמן טעינה ומעל {n}% סוללה.',
    battery: 'סוללה', charging: 'בטעינה', onBattery: 'על סוללה', speed: 'מהירות', casesDone: 'מקרים שהושלמו',
    model: 'מודל', none: '—', perSecond: '{n} טוקנים לשנייה', start: 'התחל שוב', stop: 'עצור כרגע', night: 'עמעם מסך',
    nightHelp: 'הקש בכל מקום כדי להעיר', unpair: 'בטל צימוד', unpaired: 'הטלפון הזה כבר לא מצומד.',
    awake: 'המסך נשאר דולק בזמן עבודה', awakeNo: 'הדפדפן עלול לכבות את המסך; השאר אותו דולק בהגדרות.',
    restsUntil: 'חוזר לעבודה ב-{t}', error: 'משהו השתבש: {m}', offline: 'אין חיבור למחשב. מנסה שוב…',
    unsupportedHelp: 'השתמש בגרסה עדכנית של Chrome,‏ Edge,‏ Firefox או Safari. הדף צריך Web Workers והצפנה מאובטחת.',
  },
  es: {
    title: 'Ayudante en el teléfono', subtitle: 'Ejecuta casos de evaluación para tu ordenador con ModelAnvil mientras el teléfono se carga.',
    pairTitle: 'Vincular este teléfono', pairHelp: 'En tu ordenador, abre Infraestructura › Teléfonos y elige Añadir un teléfono. Escribe el código que muestra.',
    code: 'Código de vinculación', name: 'Nombre de este teléfono', pair: 'Vincular', pairing: 'Vinculando…',
    ready: 'Trabajando', waitingWork: 'Esperando trabajo', downloading: 'Descargando el modelo', running: 'Ejecutando un caso',
    stopped: 'Detenido por ahora', hidden: 'Mantén esta página abierta en pantalla', confirm_plugged: 'Conecta el teléfono al cargador',
    not_charging: 'Esperando el cargador', charging_up: 'Cargando primero', charger_weak: 'En pausa: la batería bajó estando enchufado',
    cooling: 'En pausa para enfriarse', unsupported: 'Este navegador no puede ejecutar modelos',
    helpConfirm: 'Este navegador no sabe si el teléfono se está cargando. Actívalo solo mientras esté enchufado.',
    confirmLabel: 'El teléfono está enchufado', helpCharging: 'Solo trabaja mientras se carga y con más del {n}% de batería.',
    battery: 'Batería', charging: 'cargando', onBattery: 'con batería', speed: 'Velocidad', casesDone: 'Casos hechos',
    model: 'Modelo', none: '—', perSecond: '{n} tokens/s', start: 'Volver a empezar', stop: 'Detener por ahora', night: 'Atenuar la pantalla',
    nightHelp: 'Toca en cualquier sitio para volver', unpair: 'Desvincular este teléfono', unpaired: 'Este teléfono ya no está vinculado.',
    awake: 'La pantalla se mantiene encendida mientras trabaja', awakeNo: 'Este navegador puede apagar la pantalla; mantenla encendida en los ajustes.',
    restsUntil: 'Vuelve al trabajo a las {t}', error: 'Algo salió mal: {m}', offline: 'No se puede conectar con tu ordenador. Reintentando…',
    unsupportedHelp: 'Usa una versión reciente de Chrome, Edge, Firefox o Safari. La página necesita Web Workers y criptografía segura.',
  },
  de: {
    title: 'Helfer auf dem Telefon', subtitle: 'Führt Evaluierungsfälle für deinen ModelAnvil-Computer aus, während das Telefon lädt.',
    pairTitle: 'Dieses Telefon koppeln', pairHelp: 'Öffne auf deinem Computer Infrastruktur › Telefone und wähle Telefon hinzufügen. Gib den angezeigten Code ein.',
    code: 'Kopplungscode', name: 'Name für dieses Telefon', pair: 'Koppeln', pairing: 'Wird gekoppelt…',
    ready: 'Arbeitet', waitingWork: 'Wartet auf Arbeit', downloading: 'Lädt das Modell', running: 'Führt einen Fall aus',
    stopped: 'Vorerst gestoppt', hidden: 'Lass diese Seite auf dem Bildschirm geöffnet', confirm_plugged: 'Schließ das Telefon an',
    not_charging: 'Wartet auf das Ladegerät', charging_up: 'Lädt zuerst', charger_weak: 'Pause: Akku sank trotz Ladegerät',
    cooling: 'Pause zum Abkühlen', unsupported: 'Dieser Browser kann keine Modelle ausführen',
    helpConfirm: 'Dieser Browser erkennt nicht, ob das Telefon lädt. Schalte dies nur ein, solange es angeschlossen ist.',
    confirmLabel: 'Das Telefon ist angeschlossen', helpCharging: 'Arbeitet nur beim Laden und über {n} % Akku.',
    battery: 'Akku', charging: 'lädt', onBattery: 'im Akkubetrieb', speed: 'Geschwindigkeit', casesDone: 'Erledigte Fälle',
    model: 'Modell', none: '—', perSecond: '{n} Tokens/s', start: 'Wieder starten', stop: 'Vorerst stoppen', night: 'Bildschirm abdunkeln',
    nightHelp: 'Zum Aufwecken irgendwo tippen', unpair: 'Kopplung aufheben', unpaired: 'Dieses Telefon ist nicht mehr gekoppelt.',
    awake: 'Der Bildschirm bleibt beim Arbeiten an', awakeNo: 'Dieser Browser schaltet den Bildschirm eventuell aus; lass ihn in den Einstellungen an.',
    restsUntil: 'Arbeitet ab {t} weiter', error: 'Etwas ist schiefgelaufen: {m}', offline: 'Computer nicht erreichbar. Neuer Versuch…',
    unsupportedHelp: 'Verwende ein aktuelles Chrome, Edge, Firefox oder Safari. Die Seite braucht Web Workers und sichere Kryptografie.',
  },
};

const lang = (navigator.language || 'en').slice(0, 2).toLowerCase();
const S = STRINGS[lang] || STRINGS.en;
document.documentElement.lang = STRINGS[lang] ? lang : 'en';
document.documentElement.dir = lang === 'he' ? 'rtl' : 'ltr';
const t = (key, values = {}) => (S[key] || STRINGS.en[key] || key).replace(/\{(\w+)\}/g, (_, k) => String(values[k] ?? ''));

const TOKEN_KEY = 'modelanvil-phone-token';
const NAME_KEY = 'modelanvil-phone-name';
const CONFIRM_KEY = 'modelanvil-phone-plugged';
const app = document.getElementById('app');

const state = {
  token: localStorage.getItem(TOKEN_KEY), name: localStorage.getItem(NAME_KEY) || '',
  minLevel: 30, battery: null, batterySupported: false, charging: null, level: null,
  confirmedPluggedIn: localStorage.getItem(CONFIRM_KEY) === '1', stoppedByUser: false,
  coolingUntil: 0, drainingUntil: 0, visible: document.visibilityState === 'visible',
  runtimeOk: typeof Worker === 'function' && !!(globalThis.crypto && crypto.subtle),
  activity: 'idle', progress: null, casesDone: 0, tokensPerSecond: null, model: null, error: '', offline: false,
  wakeLock: null, wakeLockSupported: 'wakeLock' in navigator, night: false,
};
const heat = new HeatWatch();
const drain = new DrainWatch();
let worker = null;
let current = null; // {unit, resolve}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === 'class') node.className = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, '');
    else if (value !== false && value != null) node.setAttribute(key, value);
  }
  for (const child of children.flat()) if (child != null && child !== false) node.append(child);
  return node;
}

async function api(path, body, { method = 'POST' } = {}) {
  const response = await fetch(path, {
    method, cache: 'no-store',
    headers: { 'Content-Type': 'application/json', ...(state.token ? { Authorization: `Bearer ${state.token}` } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (response.status === 403 && state.token) { forget(); throw new Error(t('unpaired')); }
  if (response.status === 204) return null;
  const value = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(value.error || `HTTP ${response.status}`);
  return value;
}

function forget() {
  localStorage.removeItem(TOKEN_KEY);
  state.token = null;
  stopWorker();
  render();
}

// ------------------------------------------------------------------ battery, screen, rules

async function watchBattery() {
  if (!navigator.getBattery) return;
  try {
    const battery = await navigator.getBattery();
    state.battery = battery;
    state.batterySupported = true;
    const update = () => {
      state.charging = battery.charging;
      state.level = Math.round(battery.level * 100);
      if (drain.record(state.level, state.charging, state.activity === 'running')) state.drainingUntil = Date.now() + WEAK_CHARGER_MS;
      tick();
    };
    battery.addEventListener('chargingchange', update);
    battery.addEventListener('levelchange', update);
    update();
  } catch { /* not allowed here: fall back to asking */ }
}

function rules() {
  return decide({ ...state, now: Date.now() });
}

async function keepAwake(on) {
  if (!state.wakeLockSupported) return;
  try {
    if (on && !state.wakeLock && state.visible) {
      state.wakeLock = await navigator.wakeLock.request('screen');
      state.wakeLock.addEventListener('release', () => { state.wakeLock = null; });
    } else if (!on && state.wakeLock) {
      await state.wakeLock.release();
      state.wakeLock = null;
    }
  } catch { state.wakeLock = null; }
}

document.addEventListener('visibilitychange', () => { state.visible = document.visibilityState === 'visible'; tick(); });

// ------------------------------------------------------------------ the work loop

function startWorker() {
  if (worker) return worker;
  worker = new Worker('/worker.js', { type: 'module' });
  worker.onmessage = (event) => {
    const message = event.data;
    if (message.type === 'progress') {
      state.activity = message.phase === 'download' ? 'downloading' : 'running';
      state.progress = message;
      render();
    } else if (current && (message.type === 'result' || message.type === 'error')) {
      const done = current;
      current = null;
      done.resolve(message);
    }
  };
  worker.onerror = (event) => {
    if (current) { const done = current; current = null; done.resolve({ type: 'error', message: event.message || 'worker failed' }); }
  };
  return worker;
}

function stopWorker() {
  if (worker && current) worker.postMessage({ type: 'stop' });
}

function runUnit(unit) {
  return new Promise((resolve) => {
    current = { unit, resolve };
    startWorker().postMessage({ type: 'run', unit, token: state.token });
  });
}

async function heartbeat() {
  if (!state.token) return;
  const decision = rules();
  try {
    const reply = await api('/v1/heartbeat', { state: {
      charging: state.charging, battery_percent: state.level, battery_supported: state.batterySupported,
      working: state.activity === 'running' || state.activity === 'downloading', reason: decision.reason,
      tokens_per_second: state.tokensPerSecond ? Math.round(state.tokensPerSecond * 10) / 10 : null,
      cases_done: state.casesDone, memory_bytes: navigator.deviceMemory ? Math.round(navigator.deviceMemory * 1024 ** 3) : null,
      runtime_ok: state.runtimeOk && decision.reason !== 'unsupported', wake_lock: !!state.wakeLock,
      plugged_in_confirmed: state.confirmedPluggedIn, model: state.model, cooling_until: state.coolingUntil || null,
    } });
    if (reply) { state.minLevel = reply.min_battery_percent ?? state.minLevel; state.name = reply.name || state.name; }
    state.offline = false;
  } catch {
    if (!state.token) return;
    state.offline = true;
  }
  render();
}

let looping = false;
async function loop() {
  if (looping) return;
  looping = true;
  try {
    while (state.token && rules().work) {
      await keepAwake(true);
      state.activity = 'waiting';
      render();
      let unit;
      try {
        unit = await api('/v1/work/next?wait=25', {});
        state.offline = false;
      } catch (error) {
        state.offline = true;
        render();
        await new Promise((resolve) => setTimeout(resolve, 5000));
        continue;
      }
      if (!unit) continue;
      if (!rules().work) { await api(`/v1/work/${unit.unit_id}/release`, {}).catch(() => {}); break; }
      state.activity = 'running';
      drain.reset();
      const message = await runUnit(unit);
      if (message.type === 'error') {
        state.error = message.message;
        // Tell the computer: it tries the case again, and fails it after a few errors instead of looping.
        await api(`/v1/work/${unit.unit_id}/error`, { message: String(message.message || '').slice(0, 300) }).catch(() => {});
        state.activity = 'idle';
        render();
        await new Promise((resolve) => setTimeout(resolve, 30000));
        continue;
      }
      const result = message.result;
      if (result.finish === 'paused') {
        await api(`/v1/work/${unit.unit_id}/release`, {}).catch(() => {});
        continue;
      }
      await api(`/v1/work/${unit.unit_id}/result`, { tokens: result.tokens, finish: result.finish, seconds: result.seconds }).catch(() => {});
      state.error = '';
      state.casesDone += 1;
      state.model = unit.model.name || unit.model.key.slice(0, 8);
      const speed = caseSpeed(result);
      if (speed) {
        state.tokensPerSecond = speed;
        if (heat.record(unit.model.key, speed)) state.coolingUntil = Date.now() + COOL_DOWN_MS;
      }
      render();
    }
  } finally {
    looping = false;
    state.activity = 'idle';
    state.progress = null;
    await keepAwake(false);
    render();
  }
}

function tick() {
  const decision = rules();
  if (!decision.work) stopWorker(); // a running case stops after its current step and goes back to the computer
  else loop();
  render();
}

// ------------------------------------------------------------------ views

function statusLine() {
  if (state.error && state.activity === 'idle') return t('error', { m: state.error });
  if (state.offline) return t('offline');
  const decision = rules();
  if (!decision.work) return t(decision.reason);
  if (state.activity === 'downloading') return t('downloading');
  if (state.activity === 'running') return t('running');
  return t('waitingWork');
}

function pairView() {
  const params = new URLSearchParams(location.hash.slice(1));
  const form = el('form', { class: 'card', onsubmit: async (event) => {
    event.preventDefault();
    const data = new FormData(form);
    const button = form.querySelector('button');
    button.disabled = true;
    button.textContent = t('pairing');
    try {
      const reply = await api('/v1/pair', { code: data.get('code'), name: data.get('name') });
      state.token = reply.token;
      state.name = reply.name;
      localStorage.setItem(TOKEN_KEY, reply.token);
      localStorage.setItem(NAME_KEY, reply.name);
      history.replaceState(null, '', '/');
      start();
    } catch (error) {
      form.querySelector('.form-error').textContent = error.message;
      button.disabled = false;
      button.textContent = t('pair');
    }
  } },
  el('h2', {}, t('pairTitle')),
  el('p', { class: 'muted' }, t('pairHelp')),
  el('label', {}, t('code'), el('input', { name: 'code', required: true, autocomplete: 'one-time-code', autocapitalize: 'characters',
    spellcheck: 'false', inputmode: 'text', placeholder: 'XXXX-XXXX-XXXX', value: params.get('code') || '' })),
  el('label', {}, t('name'), el('input', { name: 'name', maxlength: '60', value: state.name || guessName() })),
  el('p', { class: 'form-error', role: 'alert' }),
  el('button', { type: 'submit', class: 'primary' }, t('pair')));
  return form;
}

function guessName() {
  const ua = navigator.userAgent;
  if (/iPhone/.test(ua)) return 'iPhone';
  if (/iPad/.test(ua)) return 'iPad';
  const android = ua.match(/Android [\d.]+; ([^;)]+?)(?: Build|\))/);
  return android ? android[1].trim().slice(0, 40) : 'Phone';
}

function workView() {
  const decision = rules();
  const tone = decision.work ? (state.activity === 'running' || state.activity === 'downloading' ? 'working' : 'ready') : 'resting';
  const rest = decision.reason === 'cooling' ? state.coolingUntil : decision.reason === 'charger_weak' ? state.drainingUntil : 0;
  const progress = state.progress;
  let bar = null;
  if (progress && (state.activity === 'running' || state.activity === 'downloading')) {
    const fraction = progress.phase === 'download' ? progress.bytes / progress.totalBytes : progress.done / progress.total;
    const fill = el('span');
    fill.style.inlineSize = `${Math.round(fraction * 100)}%`; // CSSOM, allowed by the page's style policy
    bar = el('div', { class: 'bar', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(fraction * 100)) }, fill);
  }
  const battery = state.batterySupported
    ? `${state.level ?? '?'}% · ${state.charging ? t('charging') : t('onBattery')}` : t('none');
  return el('div', { class: 'stack' },
    el('section', { class: `card status ${tone}` },
      el('p', { class: 'eyebrow' }, state.name),
      el('h2', { class: 'state' }, statusLine()),
      rest ? el('p', { class: 'muted' }, t('restsUntil', { t: new Date(rest).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) })) : null,
      decision.reason === 'unsupported' ? el('p', { class: 'muted' }, t('unsupportedHelp')) : null,
      bar),
    el('section', { class: 'card' },
      el('dl', { class: 'facts' },
        el('div', {}, el('dt', {}, t('battery')), el('dd', {}, battery)),
        el('div', {}, el('dt', {}, t('speed')), el('dd', {}, state.tokensPerSecond ? t('perSecond', { n: state.tokensPerSecond.toFixed(1) }) : t('none'))),
        el('div', {}, el('dt', {}, t('casesDone')), el('dd', {}, String(state.casesDone))),
        el('div', {}, el('dt', {}, t('model')), el('dd', {}, state.model || t('none')))),
      state.batterySupported
        ? el('p', { class: 'muted' }, t('helpCharging', { n: state.minLevel }))
        : el('div', {},
          el('p', { class: 'muted' }, t('helpConfirm')),
          el('label', { class: 'check' }, el('input', { type: 'checkbox', checked: state.confirmedPluggedIn, onchange: (event) => {
            state.confirmedPluggedIn = event.target.checked;
            localStorage.setItem(CONFIRM_KEY, event.target.checked ? '1' : '0');
            tick();
          } }), t('confirmLabel'))),
      el('p', { class: 'muted small' }, state.wakeLockSupported ? t('awake') : t('awakeNo'))),
    el('div', { class: 'actions' },
      el('button', { class: 'primary', onclick: () => { state.stoppedByUser = !state.stoppedByUser; tick(); } },
        state.stoppedByUser ? t('start') : t('stop')),
      el('button', { onclick: () => { state.night = true; render(); } }, t('night')),
      el('button', { class: 'quiet', onclick: async () => { await api('/v1/unpair', {}).catch(() => {}); forget(); } }, t('unpair'))));
}

function render() {
  if (!state.token && app.querySelector('form')) return; // keep what is being typed
  app.replaceChildren(...[
    el('header', { class: 'top' },
      el('img', { src: '/icon.svg', alt: '', width: '32', height: '32' }),
      el('div', {}, el('h1', {}, t('title')), el('p', { class: 'muted' }, t('subtitle')))),
    state.token ? workView() : pairView(),
    state.night ? el('div', { class: 'night', role: 'button', tabindex: '0', onclick: () => { state.night = false; render(); } },
      el('p', {}, statusLine()), el('p', { class: 'small' }, t('nightHelp'))) : null,
  ].filter(Boolean)); // replaceChildren would print a null as text

}

function start() {
  render();
  heartbeat();
  tick();
}

watchBattery().finally(() => {
  render();
  if (state.token) start();
});
setInterval(heartbeat, 15000);
setInterval(() => { if (state.token) tick(); }, 30000); // rest timers end, page comes back
render();
