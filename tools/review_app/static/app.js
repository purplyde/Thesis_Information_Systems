'use strict';

const FIELDS = ['scope_status', 'domain_relation', 'nearest_intent', 'alternative_intent', 'rationale'];
const LABELS = {
  scope_status: 'Scope', domain_relation: 'Domain', nearest_intent: 'Nearest intent',
  alternative_intent: 'Alternative intent', rationale: 'Rationale',
};
const $ = (id) => document.getElementById(id);

let rows = [], reviews = {}, defs = {}, labels = [];
let idx = 0, form = {}, note = '';
let statusFilter = 'all', scopeFilter = '', query = '';
let timer = null, pending = null, queue = Promise.resolve(), lastError = '';

const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* ignore */ } },
};

function statusOf(sid) { return (reviews[sid] && reviews[sid].status) || 'unreviewed'; }
function sameAsClaude(f, row) { return FIELDS.every((k) => f[k] === row.claude[k]); }

function matches(i) {
  const r = rows[i];
  if (statusFilter !== 'all' && statusOf(r.sample_id) !== statusFilter) return false;
  if (scopeFilter === 'nonunrelated') {
    if (r.claude.domain_relation === 'unrelated') return false;
  } else if (scopeFilter && r.claude.scope_status !== scopeFilter) return false;
  if (query && !(r.text.toLowerCase().includes(query) || r.sample_id.toLowerCase().includes(query))) return false;
  return true;
}

/* ---------- list ---------- */
function renderList() {
  const list = $('list');
  list.innerHTML = '';
  let n = 0;
  const frag = document.createDocumentFragment();
  rows.forEach((r, i) => {
    if (!matches(i)) return;
    n++;
    const li = document.createElement('li');
    li.dataset.i = i;
    li.innerHTML = `<span class="dot"></span><div><div class="t"></div><div class="s"></div></div>`;
    li.querySelector('.t').textContent = r.text;
    li.querySelector('.s').textContent = `${i + 1}. ${r.claude.scope_status} · ${r.claude.domain_relation}`;
    li.addEventListener('click', () => go(i));
    frag.appendChild(li);
    paintItem(li);
  });
  list.appendChild(frag);
  $('list-count').textContent = `${n} of ${rows.length} shown`;
  markCurrent();
}

function paintItem(li) {
  const st = statusOf(rows[li.dataset.i].sample_id);
  li.querySelector('.dot').className = `dot ${st}`;
}

function markCurrent() {
  document.querySelectorAll('#list li.current').forEach((li) => li.classList.remove('current'));
  const li = document.querySelector(`#list li[data-i="${idx}"]`);
  if (li) { li.classList.add('current'); li.scrollIntoView({ block: 'nearest' }); }
}

function renderProgress() {
  let a = 0, c = 0;
  rows.forEach((r) => { const s = statusOf(r.sample_id); if (s === 'approved') a++; if (s === 'changed') c++; });
  const done = a + c;
  $('bar-fill').style.width = `${(100 * done) / rows.length}%`;
  $('progress-text').textContent = `${done} / ${rows.length} reviewed · ${a} approved · ${c} changed`;
}

/* ---------- detail ---------- */
function fillSelect(sel, withNA, withEmpty) {
  sel.innerHTML = '';
  const add = (v, t) => { const o = document.createElement('option'); o.value = v; o.textContent = t; sel.appendChild(o); };
  if (withEmpty) add('', '— none —');
  if (withNA) add('not_applicable', 'not_applicable');
  labels.forEach((l) => add(l, l));
}

function load(i) {
  idx = i;
  store.set('review_app.idx', String(i));
  const r = rows[i];
  const rev = reviews[r.sample_id];
  form = rev && rev.status !== 'unreviewed' ? { ...rev.fields } : { ...r.claude };
  note = (rev && rev.note) || '';
  lastError = '';
  $('sid').textContent = r.sample_id;
  $('part').textContent = `${r.partition} / ${r.source_partition}`;
  $('text').textContent = r.text;
  $('position').textContent = `Item ${i + 1} of ${rows.length}`;
  $('f-rationale').value = form.rationale;
  $('f-note').value = note;
  renderForm();
  markCurrent();
}

function renderForm() {
  const r = rows[idx];
  const st = statusOf(r.sample_id);
  const badge = $('status-badge');
  badge.textContent = st === 'unreviewed' ? 'open' : st;
  badge.className = `badge ${st}`;

  const dl = $('proposal');
  dl.innerHTML = '';
  FIELDS.forEach((k) => {
    const dt = document.createElement('dt'); dt.textContent = LABELS[k];
    const dd = document.createElement('dd'); dd.textContent = r.claude[k] || '—';
    if (form[k] !== r.claude[k]) dd.classList.add('diff');
    dl.append(dt, dd);
  });

  setSeg('f-scope', form.scope_status);
  setSeg('f-domain', form.domain_relation);
  $('f-nearest').value = form.nearest_intent;
  $('f-alt').value = form.alternative_intent;
  $('d-nearest').textContent = defs[form.nearest_intent] || (form.nearest_intent === 'not_applicable' ? 'Sentinel: no meaningful comparison.' : '');
  $('d-alt').textContent = defs[form.alternative_intent] || '';

  const map = { scope_status: 'f-scope', domain_relation: 'f-domain', nearest_intent: 'f-nearest',
    alternative_intent: 'f-alt', rationale: 'f-rationale' };
  FIELDS.forEach((k) => $(map[k]).closest('.field').classList.toggle('diff', form[k] !== r.claude[k]));

  $('error').hidden = !lastError;
  $('error').textContent = lastError ? `Not saved: ${lastError}` : '';
}

function setSeg(id, v) {
  $(id).querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === v));
}

/* ---------- saving ---------- */
function setSaveState(cls, text) {
  const el = $('save-state');
  el.className = `save-state ${cls}`;
  el.textContent = text;
}

function edited(delay) {
  const r = rows[idx];
  const prev = statusOf(r.sample_id);
  const status = !sameAsClaude(form, r) ? 'changed' : (prev === 'unreviewed' ? 'unreviewed' : 'approved');
  schedule({ sample_id: r.sample_id, status, fields: { ...form }, note }, delay);
  renderForm();
}

function schedule(payload, delay) {
  pending = payload;
  clearTimeout(timer);
  setSaveState('saving', 'Unsaved changes…');
  timer = setTimeout(flush, delay);
}

function flush() {
  clearTimeout(timer);
  timer = null;
  if (!pending) return queue;
  const payload = pending;
  pending = null;
  queue = queue.then(() => send(payload));
  return queue;
}

async function send(payload) {
  setSaveState('saving', 'Saving…');
  try {
    const res = await fetch('/api/review', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    const out = await res.json();
    if (!out.ok) throw new Error(out.error || 'Save failed');
    reviews[payload.sample_id] = out.review;
    if (rows[idx].sample_id === payload.sample_id) lastError = '';
    const t = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    setSaveState('saved', `Saved ${t}`);
    const li = document.querySelector(`#list li[data-i="${rows.findIndex((r) => r.sample_id === payload.sample_id)}"]`);
    if (li) paintItem(li);
    renderProgress();
    return true;
  } catch (e) {
    if (rows[idx].sample_id === payload.sample_id) lastError = e.message;
    setSaveState('failed', 'Not saved');
    return false;
  } finally {
    if (rows[idx].sample_id === payload.sample_id) renderForm();
  }
}

/* ---------- navigation ---------- */
async function go(i) {
  if (i < 0 || i >= rows.length || i === idx) return;
  await flush();
  if (lastError && !confirm(`This item was not saved (${lastError}). Leave it anyway?`)) return;
  load(i);
}

function step(dir, onlyOpen) {
  for (let i = idx + dir; i >= 0 && i < rows.length; i += dir) {
    if (matches(i) && (!onlyOpen || statusOf(rows[i].sample_id) === 'unreviewed')) return go(i);
  }
}

async function approve() {
  const r = rows[idx];
  form = { ...r.claude };
  $('f-rationale').value = form.rationale;
  pending = { sample_id: r.sample_id, status: 'approved', fields: { ...form }, note };
  renderForm();
  const ok = await flush();
  if (ok !== false && !lastError) step(1, false);
}

/* ---------- wiring ---------- */
function wire() {
  fillSelect($('f-nearest'), true, false);
  fillSelect($('f-alt'), false, true);

  $('f-scope').addEventListener('click', (e) => {
    if (!e.target.dataset.v) return; form.scope_status = e.target.dataset.v; edited(300);
  });
  $('f-domain').addEventListener('click', (e) => {
    if (!e.target.dataset.v) return; form.domain_relation = e.target.dataset.v; edited(300);
  });
  $('f-nearest').addEventListener('change', (e) => { form.nearest_intent = e.target.value; edited(300); });
  $('f-alt').addEventListener('change', (e) => { form.alternative_intent = e.target.value; edited(300); });
  $('f-rationale').addEventListener('input', (e) => { form.rationale = e.target.value; edited(800); });
  $('f-note').addEventListener('input', (e) => { note = e.target.value; edited(800); });

  $('approve').addEventListener('click', approve);
  $('reset').addEventListener('click', () => {
    form = { ...rows[idx].claude }; $('f-rationale').value = form.rationale; edited(0);
  });
  $('unreview').addEventListener('click', () => {
    const r = rows[idx];
    form = { ...r.claude }; $('f-rationale').value = form.rationale;
    schedule({ sample_id: r.sample_id, status: 'unreviewed', fields: {}, note }, 0);
    renderForm();
  });
  $('prev').addEventListener('click', () => step(-1, false));
  $('next').addEventListener('click', () => step(1, false));
  $('next-open').addEventListener('click', () => step(1, true));

  $('status-filter').addEventListener('click', (e) => {
    if (!e.target.dataset.v) return;
    statusFilter = e.target.dataset.v;
    setSeg('status-filter', statusFilter);
    renderList();
  });
  $('scope-filter').addEventListener('change', (e) => { scopeFilter = e.target.value; renderList(); });
  $('search').addEventListener('input', (e) => { query = e.target.value.trim().toLowerCase(); renderList(); });

  document.addEventListener('keydown', (e) => {
    if (e.target.closest('input, textarea, select') || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); step(1, false); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1, false); }
    else if (e.key === 'n' || e.key === 'N') step(1, true);
    else if (e.key === 'a' || e.key === 'A') approve();
  });
  window.addEventListener('beforeunload', (e) => {
    if (pending) { flush(); e.preventDefault(); e.returnValue = ''; }
  });
}

async function init() {
  const data = await (await fetch('/api/data')).json();
  rows = data.rows; reviews = data.reviews; defs = data.definitions; labels = data.labels;
  wire();
  renderList();
  renderProgress();
  setSaveState('', `Saving to ${data.review_file.split('/').pop()}`);
  $('save-state').title = data.review_file;
  const saved = parseInt(store.get('review_app.idx'), 10);
  load(Number.isInteger(saved) && saved >= 0 && saved < rows.length ? saved : 0);
}

init().catch((e) => { $('progress-text').textContent = `Failed to load: ${e.message}`; });
