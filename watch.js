// Harrington Weather - city watch log page. Reads the public log files in data/watch/ and shows them; it changes nothing.
// Design: Michael Hugh Harrington. Patent Pending. Measured values only: every number shown is read from the log.
'use strict';
const TARGETS = {
  fog:  { name: 'Dense fog',      when: 'midnight to 6 am Central (06 to 12 UTC)', event: 'visibility below half a mile in a station report' },
  snow: { name: 'Snow',           when: '6 pm to midnight Central (00 to 06 UTC)', event: 'snow reported, with at least 0.10 inch of melted precipitation (about an inch of snow)' },
  rain: { name: 'Heavy rain',     when: '6 pm to midnight Central (00 to 06 UTC)', event: 'at least 0.50 inch of rain' },
  cold: { name: 'Dangerous cold', when: 'midnight to 6 am Central (06 to 12 UTC)', event: 'a wind chill of 0\u00B0F or lower in a station report' },
  ice:  { name: 'Freezing rain',  when: '6 pm to midnight Central (00 to 06 UTC)', event: 'freezing rain or freezing drizzle in a station report' },
};
const ORDER = ['fog', 'snow', 'rain', 'cold', 'ice'];
const FIELDS = ['day', 'target', 'sid', 'window_from', 'window_to', 'made_utc', 'ours_p', 'ours_cut', 'ours_call', 'mos_run', 'mos_call', 'mos_detail', 'obs', 'obs_detail', 'status', 'checked_utc'];
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
let cities = [], recent = { days: [], rows: [] }, summary = null, full = null, city = 'All eight cities';

async function getJSON(u) { const r = await fetch(u, { cache: 'no-store', credentials: 'omit' }); if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }
function parseCSV(t) {           // small CSV reader: quoted fields may hold commas and doubled quotes
  const out = []; let row = [], f = '', q = false;
  for (let i = 0; i < t.length; i++) {
    const c = t[i];
    if (q) { if (c === '"') { if (t[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(f); f = ''; }
    else if (c === '\n') { row.push(f); out.push(row); row = []; f = ''; }
    else if (c !== '\r') f += c;
  }
  if (f !== '' || row.length) { row.push(f); out.push(row); }
  if (!out.length || out[0].join(',') !== FIELDS.join(',')) throw new Error('unexpected log file');
  return out.slice(1).filter(r => r.length === FIELDS.length).map(r => Object.fromEntries(FIELDS.map((k, i) => [k, r[i]])));
}
const DAYFMT = new Intl.DateTimeFormat('en-US', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const TIMEFMT = new Intl.DateTimeFormat('en-US', { hour: 'numeric', minute: '2-digit', timeZone: 'America/Chicago', timeZoneName: 'short' });
const nightOf = d => DAYFMT.format(new Date(d + 'T12:00:00Z'));
const pct = p => { const v = 100 * Number(p); return (v < 10 ? v.toFixed(1) : v.toFixed(0)) + '%'; };
const yn = (v, cls) => el('span', v === '1' ? 'yes' : 'no', v === '1' ? 'Yes' : 'No');

function stationsOf(name, old) {   // old: the stations no longer watched (NOAA issues no station forecast there), for their rows of the first night
  const pick = c => (old ? (c.no_noaa || []) : c.stations).map(s => ({ ...s, city: c.city, gone: !!old }));
  if (name === 'All eight cities') { const seen = new Map(); for (const c of cities) for (const s of pick(c)) if (!seen.has(s.sid)) seen.set(s.sid, s); return [...seen.values()]; }
  const c = cities.find(x => x.city === name); return c ? pick(c) : [];
}
function result(r) {
  if (r.obs === '') return r.status === 'no reports' ? ['r-none', 'Not scored: too few station reports'] : ['wait', 'Waiting'];
  const y = r.obs === '1', o = (r.ours_call === '1') === y;
  if (r.mos_call === '') return [o ? 'r-ours' : 'r-none', o ? 'Ours right (no NOAA forecast)' : 'Ours wrong (no NOAA forecast)'];
  const n = (r.mos_call === '1') === y;
  return o && n ? ['r-both', 'Both right'] : o ? ['r-ours', 'Ours right, NOAA wrong'] : n ? ['r-noaa', 'NOAA right, ours wrong'] : ['r-none', 'Both wrong'];
}
function drawCities() {
  const box = $('cities'); box.textContent = '';
  for (const name of ['All eight cities', ...cities.map(c => c.city)]) {
    const b = el('button', 'city', name); b.type = 'button'; b.setAttribute('role', 'tab'); b.setAttribute('aria-selected', name === city ? 'true' : 'false');
    b.addEventListener('click', () => { city = name; drawCities(); drawScore(); drawRows(); }); box.appendChild(b);
  }
}
function card(title, big, lines, wide) {
  const c = el('div', 'card' + (wide ? ' wide' : '')); c.appendChild(el('h3', '', title)); c.appendChild(el('div', 'big', big));
  for (const l of lines) c.appendChild(el('div', 'line', l)); return c;
}
function drawScore() {
  const box = $('score'); box.textContent = ''; if (!summary) return;
  const blk = city === 'All eight cities' ? summary.stations : summary.cities[city]; const t = blk ? blk.all : null;
  const st = stationsOf(city);
  const lines = [st.map(s => s.name + ', ' + s.st + (city === 'All eight cities' ? '' : ' (' + s.miles + ' mi)')).join('; ')]; const gone = stationsOf(city, true);
  if (gone.length) lines.push('Not watched, because NOAA issues no station forecast there: ' + gone.map(s => s.name + ', ' + s.st).join('; ') + '.');
  box.appendChild(card(city, st.length + ' stations', lines, true));
  if (!t || t.n === 0) { box.appendChild(card('Score so far', 'No nights scored yet', ['A night is scored the morning after, when NOAA\u2019s forecast and the station reports are in.'], true)); return; }
  const line = x => [x.hit + ' caught, ' + x.miss + ' missed, ' + x.false_alarm + ' false alarm' + (x.false_alarm === 1 ? '' : 's'), (x.hit + x.correct_no) + ' of ' + t.n + ' calls right'];
  box.appendChild(card('Scored so far', t.n + ' forecasts', [t.events + ' with the weather event', 'From ' + nightOf(summary.first_day)]));
  box.appendChild(card('Ours', (t.ours.hit + t.ours.correct_no) + ' of ' + t.n + ' right', line(t.ours)));
  box.appendChild(card('NOAA', (t.noaa.hit + t.noaa.correct_no) + ' of ' + t.n + ' right', line(t.noaa)));
}
function drawRows() {
  const body = $('rows'); body.textContent = ''; const st = [...stationsOf(city), ...stationsOf(city, true)]; const rank = new Map(st.map((s, i) => [s.sid, i]));
  const src = full || recent.rows; const days = [...new Set(src.map(r => r.day))].sort().reverse(); const show = new Set(full ? days : days.slice(0, 2));
  const rows = src.filter(r => show.has(r.day) && rank.has(r.sid)).sort((a, b) => a.day < b.day ? 1 : a.day > b.day ? -1 : ORDER.indexOf(a.target) - ORDER.indexOf(b.target) || rank.get(a.sid) - rank.get(b.sid));
  $('tabletitle').textContent = full ? 'The full log' : 'The last two nights';
  let last = '';
  for (const r of rows) {
    const tr = el('tr', r.day !== last && last !== '' ? 'daybreak' : ''); last = r.day; const s = st[rank.get(r.sid)], T = TARGETS[r.target];
    const c1 = el('td', 'night', nightOf(r.day)); c1.appendChild(el('span', 'd', 'written ' + TIMEFMT.format(new Date(r.made_utc.replace('Z', ':00Z')))));
    const c2 = el('td', '', T.name); c2.appendChild(el('span', 'd', T.when.split(' (')[0]));
    const c3 = el('td', '', s.name + ', ' + s.st); c3.appendChild(el('span', 'd', (city === 'All eight cities' ? s.city + ', ' : '') + s.miles + ' mi'));
    const c4 = el('td'); c4.appendChild(yn(r.ours_call)); c4.appendChild(document.createTextNode(' ' + pct(r.ours_p))); c4.appendChild(el('span', 'd', 'yes at ' + pct(r.ours_cut) + ' or more'));
    const c5 = el('td'); if (r.mos_call !== '') { c5.appendChild(yn(r.mos_call)); c5.appendChild(el('span', 'd', r.mos_detail)); } else c5.appendChild(el('span', r.mos_detail || s.gone ? 'no' : 'wait', r.mos_detail || (s.gone ? 'NOAA issues no forecast here' : 'Waiting for NOAA')));
    const c6 = el('td'); if (r.obs !== '') { c6.appendChild(yn(r.obs)); c6.appendChild(el('span', 'd', r.obs_detail)); } else c6.appendChild(el('span', r.status === 'open' ? 'wait' : 'no', r.status === 'open' ? 'Not yet' : r.obs_detail));
    const res = result(r); const c7 = el('td', res[0], res[1]);
    for (const c of [c1, c2, c3, c4, c5, c6, c7]) tr.appendChild(c); body.appendChild(tr);
  }
  $('msg').textContent = rows.length ? rows.length + ' forecasts shown.' + (full ? '' : ' Use "Show the full log" for every night since the log began.')
                                     : (src.length ? 'No forecasts for this city in the nights shown.' : 'The log is empty. The first forecasts are written on the next evening run.');
}
async function showFull() {
  const b = $('full');
  if (full) { full = null; b.textContent = 'Show the full log'; drawRows(); return; }
  b.disabled = true; b.textContent = 'Loading\u2026';
  try { const r = await fetch('data/watch/log.csv', { cache: 'no-store', credentials: 'omit' }); if (!r.ok) throw new Error('HTTP ' + r.status); full = parseCSV(await r.text()); b.textContent = 'Show only the last two nights'; drawRows(); }
  catch (e) { b.textContent = 'Show the full log'; $('msg').textContent = 'The full log could not be loaded. Use "Download the full log".'; }
  b.disabled = false;
}
async function start() {
  const defs = $('defs'); for (const k of ORDER) { const li = el('li'); li.appendChild(el('b', '', TARGETS[k].name + ': ')); li.appendChild(document.createTextNode(TARGETS[k].event + ', ' + TARGETS[k].when + '.')); defs.appendChild(li); }
  $('full').addEventListener('click', showFull);
  try { cities = (await getJSON('data/watch/cities.json')).cities; } catch (e) { $('msg').textContent = 'The city list could not be loaded.'; return; }
  try { recent = await getJSON('data/watch/recent.json'); summary = await getJSON('data/watch/summary.json'); } catch (e) { recent = { days: [], rows: [] }; summary = null; }
  drawCities(); drawScore(); drawRows();
}
start();
