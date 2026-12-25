// Harrington Weather - Patent Pending. Design: Michael Hugh Harrington.
// Security notes: no inline code (the page's Content-Security-Policy allows only this site's own scripts), every piece of
// text that comes from outside (NOAA, forecast files) is written with textContent, never as HTML, and outside data is
// checked before it is drawn.
'use strict';

// ---------- categories ----------
// Each category has its own colour family; tones go light -> dark with severity 1..4.
const CATS = [
  { id: 'fog',       name: 'Fog',                  ramp: ['#e9e9e9', '#b8b8b8', '#7d7d7d', '#3f3f3f'], ours: true },
  { id: 'snow',      name: 'Snow & ice',           ramp: ['#eef5ff', '#9cc4f2', '#3d7fd6', '#0b2a6b'], ours: true },
  { id: 'pop',       name: 'Chance of rain',       ramp: ['#d5dcf6', '#9aa9ea', '#5b6bd0', '#2a2f8f'], ours: false },
  { id: 'rain',      name: 'Heavy rain & flood',   ramp: ['#d8f3cf', '#86d26f', '#2f9a2f', '#0c4d12'], ours: true },
  { id: 'wind',      name: 'Severe wind',          ramp: ['#ffe6c4', '#ffb15c', '#ef7c00', '#8f3c00'], ours: true },
  { id: 'hail',      name: 'Hail',                 ramp: ['#cdf2ee', '#6fd3c8', '#119c8f', '#00544c'], ours: true },
  { id: 'tornado',   name: 'Tornado',              ramp: ['#fbd3f0', '#f07ad0', '#c4119a', '#6b0052'], ours: true },
  { id: 'hurricane', name: 'Hurricane & tropical', ramp: ['#e6dcf7', '#b393e6', '#7442c8', '#3a1287'], ours: false },
  { id: 'thunder',   name: 'Thunderstorms',        ramp: ['#fff8c4', '#ffe35a', '#e0b400', '#866a00'], ours: true, months: 'May to September' },
  { id: 'ice',       name: 'Freezing rain',        ramp: ['#ffe1ea', '#ff9fbb', '#e8487c', '#8f123f'], ours: true, months: 'October to April' },
  { id: 'heat',      name: 'Heat',                 ramp: ['#ffdcd6', '#ff8f7f', '#e02a1b', '#8a0a05'], ours: true, months: 'May to September' },
  { id: 'cold',      name: 'Cold & freeze',        ramp: ['#dff8ff', '#8fdcf2', '#21a9cf', '#00607e'], ours: true, months: 'October to April' },
  { id: 'humid',     name: 'Humidity',             ramp: ['#eff3c8', '#cbd66c', '#8f9e1f', '#4d5708'], ours: true, noaa: false, months: 'May to September' },
  { id: 'fire',      name: 'Fire weather',         ramp: ['#f6e2cf', '#dba57a', '#a85b25', '#5c2a08'], ours: false },
];
// noaa: false = NOAA issues no forecast of this event; the layer shows the Harrington forecast or nothing.
// months = the months a Harrington forecast was raced in and is issued in; outside them NOAA is shown.
// ahead = a Harrington forecast is also issued for two to five days ahead (the evening, 6 pm to midnight Central).
const AHEAD = new Set(['snow', 'rain']);
const CAT = Object.fromEntries(CATS.map(c => [c.id, c]));
const DEFAULT_ON = new Set(['pop', 'fog', 'snow', 'rain', 'wind', 'hail', 'tornado', 'hurricane', 'thunder', 'ice', 'heat', 'cold']);
const STATE_VERSION = 3;      // 2: thunderstorms, freezing rain and humidity added; heat and cold became Harrington forecasts. 3: so did tornado
const MAX_FEATURES = 20000;   // refuse absurdly large files
const $ = id => document.getElementById(id);

let state = loadState();
const LEADS = 5;
let lead = 1;                 // how many days ahead the map shows: 1 to 5 (always starts at 1; not saved)

// ---------- one to five days ahead ----------
// The evenings run from 00 to 06 UTC (6 pm to midnight Central). Evening 1 is the one that has not ended yet.
const HOUR = 3600000, DAY_MS = 24 * HOUR;
function evening(n) {
  const from = Math.floor((Date.now() - 6 * HOUR) / DAY_MS) * DAY_MS + n * DAY_MS;
  return { from: new Date(from), to: new Date(from + 6 * HOUR) };
}
// The forecast day that NOAA's outlooks use around that evening: 12 UTC to 12 UTC.
function aroundEvening(n) { const e = evening(n); return { from: +e.from - 12 * HOUR, to: +e.from + 12 * HOUR }; }
const covers = (w, n) => { const m = +evening(n).from + 3 * HOUR; return !!w && w.from <= m && m < w.to; };
function loadState() {
  const base = { radar: true, clouds: false, cats: {} };
  for (const c of CATS) base.cats[c.id] = { on: DEFAULT_ON.has(c.id), src: c.ours ? 'ours' : 'noaa' };
  let s = null;
  try { s = JSON.parse(localStorage.getItem('hw_state') || 'null'); } catch (e) { s = null; }
  if (s && typeof s === 'object' && s.cats && typeof s.cats === 'object') {
    base.radar = s.radar === true; base.clouds = s.clouds === true;
    for (const c of CATS) {
      const v = s.cats[c.id];
      if (v && typeof v === 'object') {
        base.cats[c.id].on = v.on === true;
        base.cats[c.id].src = (c.ours && v.src !== 'noaa') ? 'ours' : 'noaa';
      }
    }
    // Choices saved before heat and cold had a Harrington forecast say "NOAA" only because nothing else existed then.
    if (s.v !== 2 && s.v !== 3) for (const id of ['heat', 'cold']) base.cats[id].src = 'ours';
    if (s.v !== 3) base.cats.tornado.src = 'ours';
  }
  for (const c of CATS) if (c.noaa === false) base.cats[c.id].src = 'ours';
  return base;
}
function saveState() { try { state.v = STATE_VERSION; localStorage.setItem('hw_state', JSON.stringify(state)); } catch (e) { /* storage may be off */ } }

// ---------- NOAA product -> category & severity ----------
function classifyAlert(t) {
  if (typeof t !== 'string' || !t || t.length > 80) return null;
  if (/marine|small craft|gale|hazardous seas|freezing spray|brisk wind|rip current|beach|high surf|lakeshore|coastal flood|air quality|avalanche|special weather|hydrologic outlook|ashfall|tsunami/i.test(t)) return null;
  if (/hurricane force wind|^storm warning|^storm watch/i.test(t)) return null; // marine products
  const cats = [];
  if (/tornado/i.test(t)) cats.push('tornado');
  else if (/hurricane|tropical storm|storm surge|typhoon/i.test(t)) cats.push('hurricane');
  else if (/severe thunderstorm/i.test(t)) cats.push('wind', 'hail');
  else if (/ice storm|freezing rain|freezing drizzle/i.test(t)) cats.push('ice');
  else if (/winter|blizzard|snow|lake effect|sleet/i.test(t)) cats.push('snow');
  else if (/fog/i.test(t)) cats.push('fog');
  else if (/flood/i.test(t)) cats.push('rain');
  else if (/heat/i.test(t)) cats.push('heat');
  else if (/freeze|frost|cold|wind chill/i.test(t)) cats.push('cold');
  else if (/red flag|fire/i.test(t)) cats.push('fire');
  else if (/wind|dust/i.test(t)) cats.push('wind');
  if (!cats.length) return null;
  const sev = /emergency|extreme|blizzard/i.test(t) ? 4 : /warning/i.test(t) ? 3 : /watch|advisory/i.test(t) ? 2 : 1;
  return { cats, sev };
}
function spcSev(cat, dn) {
  const steps = cat === 'tornado' ? [2, 5, 10, 30] : [5, 15, 30, 45];
  let s = 0; for (let i = 0; i < 4; i++) if (dn >= steps[i]) s = i + 1; return s;
}
// Hail and wind come as the chance within 25 miles (small cells, since 25 Dec 2026) or, when those could not be made, somewhere in a large region.
const near = cat => { const w = oursWindow(cat), f = fineData && popCells && fineData[cat]; return !!(w && f && f.from === +w.from); };
const within25 = cat => cat === 'tornado' || ((cat === 'hail' || cat === 'wind') && near(cat));
const oursSev = (p, cat) => within25(cat) ? spcSev(cat, Math.round(p * 100)) : oursLevel(p);      // chances within 25 miles are small numbers: NOAA's own steps
const oursWhat = cat => within25(cat) && cat !== 'tornado' ? { hail: 'hail of 1 inch or more within 25 miles', wind: 'severe thunderstorm wind (58 mph or more, or damage) within 25 miles' }[cat] : OURS_WHAT[cat];
function oursLevel(p) { return p >= 0.75 ? 4 : p >= 0.5 ? 3 : p >= 0.25 ? 2 : p >= 0.10 ? 1 : 0; }

// ---------- map ----------
const STYLE = 'https://tiles.openfreemap.org/styles/liberty';
const map = new maplibregl.Map({
  container: 'map', style: STYLE,
  center: [-96.5, 38.5], zoom: 3.6, minZoom: 2.5, maxZoom: 12, attributionControl: { compact: true }
});
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
map.addControl(new maplibregl.GeolocateControl({ positionOptions: { enableHighAccuracy: false }, trackUserLocation: false }), 'top-right');
map.addControl(new maplibregl.ScaleControl({ unit: 'imperial' }), 'bottom-right');

const WMS = (base, layer, t) => `${base}?service=WMS&version=1.3.0&request=GetMap&layers=${layer}&styles=&format=image/png&transparent=true&crs=EPSG:3857&width=512&height=512&bbox={bbox-epsg-3857}&_t=${t}`;
const RADAR = t => WMS('https://opengeo.ncep.noaa.gov/geoserver/conus/conus_bref_qcd/ows', 'conus_bref_qcd', t);
const CLOUDS = t => WMS('https://nowcoast.noaa.gov/geoserver/satellite/wms', 'goes_longwave_imagery', t);
let firstSymbol;
function stamp() { return Math.floor(Date.now() / 300000); } // changes every 5 minutes

function setRaster(id, urlFn, opacity, visible) {
  if (map.getLayer(id)) map.removeLayer(id);
  if (map.getSource(id)) map.removeSource(id);
  map.addSource(id, { type: 'raster', tiles: [urlFn(stamp())], tileSize: 512, attribution: 'NOAA' });
  map.addLayer({ id, type: 'raster', source: id, paint: { 'raster-opacity': opacity, 'raster-fade-duration': 0 },
                 layout: { visibility: visible ? 'visible' : 'none' } }, map.getLayer('wx-fill') ? 'wx-fill' : firstSymbol);
}

const EMPTY = { type: 'FeatureCollection', features: [] };
let popCells = null, popData = null, fineData = null;
let aheadFC = null, aheadMeta = null, spcAhead = [], wpcAhead = [];
let alertsFC = EMPTY, spcFC = { tornado: EMPTY, hail: EMPTY, wind: EMPTY }, spcThunderFC = EMPTY, nhcFC = EMPTY, oursFC = null, oursMeta = null;
const loaded = { alerts: null, radar: null };

function colorExpr() {
  const e = ['match', ['get', 'key']];
  for (const c of CATS) for (let s = 1; s <= 4; s++) e.push(`${c.id}${s}`, c.ramp[s - 1]);
  e.push('#888'); return e;
}
// A Harrington forecast is used only if it was published for that category and its forecast window has not ended.
function oursWindow(cat) {
  const w = oursFC && oursMeta && oursMeta.cats && typeof oursMeta.cats === 'object' ? oursMeta.cats[cat] : null;
  if (!w || typeof w.from !== 'string' || typeof w.to !== 'string') return null;
  const from = Date.parse(w.from), to = Date.parse(w.to);
  if (!isFinite(from) || !isFinite(to) || Date.now() >= to) return null;
  return { from: new Date(from), to: new Date(to) };
}
// The newest Harrington forecast for evening n (2 to 5). Until the two-day forecast of an evening is out (about 1:40 pm
// Central), the three-day forecast issued for that same evening the day before is shown.
function aheadWindow(cat, n) {
  if (!aheadFC || !AHEAD.has(cat)) return null;
  const e = evening(n);
  for (let k = n; k <= LEADS; k++) {
    const w = aheadMeta.cats[cat + k];
    if (w && Date.parse(w.from) === +e.from) return { from: e.from, to: e.to, made: new Date(Date.parse(w.made)), key: cat + k, days: k };
  }
  return null;
}
const hasOurs = c => c.ours && (lead === 1 || AHEAD.has(c.id));
const curWindow = cat => lead === 1 ? oursWindow(cat) : aheadWindow(cat, lead);
const dateTime = d => d.toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
function windowText(w) {
  const tm = d => d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  const wd = d => d.toLocaleDateString([], { weekday: 'short' });
  return `${wd(w.from)} ${tm(w.from)} to ${wd(w.to) === wd(w.from) ? '' : wd(w.to) + ' '}${tm(w.to)}`;
}
// What each Harrington chance means, exactly as it was scored in the races.
const OURS_WHAT = {
  fog: 'dense fog (visibility under half a mile)',
  snow: 'snow (about an inch or more)',
  rain: 'heavy rain (half an inch or more)',
  wind: 'severe thunderstorm wind somewhere in this region',
  hail: 'hail an inch or larger somewhere in this region',
  tornado: 'a tornado within 25 miles',
  thunder: 'a thunderstorm at or near this spot this afternoon',
  ice: 'freezing rain or freezing drizzle this evening',
  heat: 'a heat index of 100°F or more this afternoon',
  cold: 'a wind chill of 0°F or lower tonight',
  humid: 'a dew point of 70°F or more this afternoon (muggy air)',
};
// NOAA's chance of rain or other precipitation (0.01 inch or more), drawn under everything else. For 1 day: the 12-hour period
// now and the next one; further ahead: day and night of that day.
const popSev = p => p >= 75 ? 4 : p >= 55 ? 3 : p >= 25 ? 2 : p >= 15 ? 1 : 0;      // slight chance, chance, likely, nearly certain
function popFeatures() {
  if (!popCells || !popData || !state.cats.pop.on) return [];
  const a = aroundEvening(lead), P = lead === 1 ? popData.filter(q => q.to > Date.now()).slice(0, 2) : popData.filter(q => q.from >= a.from && q.to <= a.to);
  if (!P.length || (lead === 1 && P[0].from > Date.now() + HOUR)) return [];
  const name = q => new Date(q.from + 3 * HOUR).toLocaleDateString([], { weekday: 'short' }) + (new Date(q.from).getUTCHours() === 12 ? ' daytime' : ' night'), names = P.map(name), out = [];
  for (let i = 0; i < popCells.length; i++) {
    const v = P.map(q => q.p[i]), m = Math.max(...v), sev = popSev(m); if (!sev) continue;
    out.push({ type: 'Feature', geometry: popCells[i], properties: { key: 'pop' + sev, cat: 'pop', sev, src: 'NOAA National Weather Service',
      title: `${m}% chance of rain (or snow)`, sub: v.map((x, k) => `${names[k]} ${x < 0 ? 'no data' : x + '%'}`).join(', ') + ' · 0.01 inch or more' } });
  }
  return out;
}
// Zoomed in, fog, snow and heavy rain are drawn in smaller cells (about 28 miles across), each with its own forecast.
const FINE_ZOOM = 5;
const zoomedIn = () => map.getZoom() >= FINE_ZOOM;
function cellsOf(key, w, big) {      // the features of one Harrington forecast: small cells when zoomed in and issued, else the large ones
  const small = within25(key), f = fineData && popCells && (small || zoomedIn()) ? fineData[key] : null, least = key === 'tornado' ? 2 : small ? 5 : 10;      // tornado, hail and wind: always the small cells
  if (!f || f.from !== +w.from) return big.features.filter(x => x.properties.cat === key).map(x => ({ geometry: x.geometry, p: x.properties.p }));
  const out = []; for (let i = 0; i < f.p.length; i++) if (f.p[i] >= least) out.push({ geometry: popCells[i], p: f.p[i] / 100, i }); return out;
}
// the chance of 2-inch hail in the same cell, for the hail box
function bigHail(cat, i, w) { const f = cat === 'hail' && i !== undefined && fineData && fineData.sighail; return f && f.from === +w.from && f.p[i] >= 1 ? `${f.p[i]}% chance of 2-inch hail · ` : ''; }
let wasIn = false;
map.on('zoomend', () => { if (zoomedIn() !== wasIn) { wasIn = zoomedIn(); redraw(); } });
function buildAhead() {
  // Two to five days ahead: Harrington snow and heavy rain, and NOAA's own outlooks and alerts for that day.
  const out = [], around = aroundEvening(lead), day = evening(lead).from.toLocaleDateString([], { weekday: 'short', month: 'short', day: 'numeric' });
  const push = (f, cat, sev, src, title, sub) => {
    if (sev && f.geometry) out.push({ type: 'Feature', geometry: f.geometry, properties: { key: cat + sev, cat, sev, src, title, sub } });
  };
  const on = id => state.cats[id].on;
  for (const c of CATS) {
    const st = state.cats[c.id]; if (!st.on || c.noaa === false) continue;
    const w = st.src === 'ours' ? aheadWindow(c.id, lead) : null;
    if (w) for (const f of cellsOf(w.key, w, aheadFC))
      push(f, c.id, oursSev(f.p, c.id), 'Harrington', `${Math.round(f.p * 100)}% chance of ${OURS_WHAT[c.id]}`, `${windowText(w)} · ${w.days}-day forecast issued ${dateTime(w.made)}`);
    for (const f of alertsFC.features) {
      const cl = classifyAlert(f.properties.prod_type); if (!cl || !cl.cats.includes(c.id) || (w && cl.sev < 3)) continue;
      const a = Date.parse(f.properties.onset), b = Date.parse(f.properties.ends);           // in force at some time of that day
      if (!isFinite(a) || !isFinite(b) || a >= around.to || b <= around.from) continue;
      push(f, c.id, cl.sev, 'NOAA NWS', f.properties.prod_type, `${dateTime(new Date(a))} to ${dateTime(new Date(b))}`);
    }
    if (w) continue;
    for (const o of spcAhead) if (covers(o, lead)) {
      if (o.kind === c.id) push(o, c.id, spcSev(c.id, o.dn), 'NOAA Storm Prediction Center', `${c.name} outlook: ${o.dn}% chance within 25 miles`, day);
      // Three days ahead NOAA gives one chance for any severe weather; it is drawn once, under the first of these that is on.
      if (o.kind === 'any' && c.id === ['wind', 'hail', 'tornado'].find(on)) push(o, c.id, spcSev('wind', o.dn), 'NOAA Storm Prediction Center', `Severe weather outlook (wind, hail or tornado): ${o.dn}% chance within 25 miles`, day);
      if (o.kind === 'tstm' && c.id === 'thunder') push(o, 'thunder', 2, 'NOAA Storm Prediction Center', 'Thunderstorms expected (general thunderstorm outlook)', day);
    }
    for (const o of wpcAhead) if (o.kind === c.id && covers(o, lead)) push(o, c.id, o.sev, 'NOAA Weather Prediction Center', o.title, day);
    if (c.id === 'hurricane') for (const f of nhcFC.features) push(f, 'hurricane', 3, 'NOAA National Hurricane Center', 'Forecast cone' + (f.properties.stormname ? ': ' + f.properties.stormname.slice(0, 40) : ''), '');
  }
  out.sort((a, b) => a.properties.sev - b.properties.sev);
  return { type: 'FeatureCollection', features: popFeatures().concat(out) };
}
function buildWx() {
  if (lead > 1) return buildAhead();
  // Combine all sources into one collection according to the user's choices.
  const out = [];
  const push = (f, cat, sev, src, title, sub) => {
    if (!sev || !f.geometry) return;
    out.push({ type: 'Feature', geometry: f.geometry, properties: { key: cat + sev, cat, sev, src, title, sub } });
  };
  for (const c of CATS) {
    const st = state.cats[c.id]; if (!st.on) continue;
    const w = (st.src === 'ours' && c.ours) ? oursWindow(c.id) : null;
    if (w) {
      const sub = windowText(w);
      for (const f of cellsOf(c.id, w, oursFC))
        push(f, c.id, oursSev(f.p, c.id), 'Harrington', `${Math.round(f.p * 100)}% chance of ${oursWhat(c.id)}`, bigHail(c.id, f.i, w) + sub);
      // Safety: active National Weather Service warnings stay on the map while a Harrington forecast is shown.
      for (const f of alertsFC.features) {
        const cl = classifyAlert(f.properties.prod_type); if (!cl || cl.sev < (c.id === 'tornado' ? 2 : 3) || !cl.cats.includes(c.id)) continue;      // tornado: watches stay too
        const exp = Date.parse(f.properties.expiration);
        push(f, c.id, cl.sev, 'NOAA NWS', f.properties.prod_type, isFinite(exp) ? 'Until ' + new Date(exp).toLocaleString([], { weekday: 'short', hour: 'numeric', minute: '2-digit' }) : '');
      }
      continue;
    }
    // No current Harrington forecast for this category: NOAA is shown so the map is never blank or out of date.
    for (const f of alertsFC.features) {
      const cl = classifyAlert(f.properties.prod_type); if (!cl || !cl.cats.includes(c.id)) continue;
      const exp = Date.parse(f.properties.expiration);
      push(f, c.id, cl.sev, 'NOAA NWS', f.properties.prod_type, isFinite(exp) ? 'Until ' + new Date(exp).toLocaleString([], { weekday: 'short', hour: 'numeric', minute: '2-digit' }) : '');
    }
    if (spcFC[c.id]) for (const f of spcFC[c.id].features) {
      const dn = Number(f.properties.DN); if (!isFinite(dn) || dn <= 0) continue;
      push(f, c.id, spcSev(c.id, dn), 'NOAA Storm Prediction Center', `${c.name} outlook: ${dn}% chance within 25 miles`, 'Today');
    }
    if (c.id === 'thunder') for (const f of spcThunderFC.features)
      push(f, 'thunder', 2, 'NOAA Storm Prediction Center', 'Thunderstorms expected (general thunderstorm outlook)', 'Today');
    if (c.id === 'hurricane') for (const f of nhcFC.features) {
      const nm = f.properties.stormname || f.properties.STORMNAME;
      push(f, 'hurricane', 3, 'NOAA National Hurricane Center', 'Forecast cone' + (typeof nm === 'string' ? ': ' + nm.slice(0, 40) : ''), '');
    }
  }
  out.sort((a, b) => a.properties.sev - b.properties.sev);
  return { type: 'FeatureCollection', features: popFeatures().concat(out) };
}
function redraw() {
  const src = map.getSource('wx');
  if (src) { const fc = buildWx(); drawn = new Set(fc.features.map(f => f.properties.cat)); src.setData(fc); }
  updateStatus(); updateScale();
}
function popupNode(features) {
  const box = document.createElement('div'); const seen = new Set();
  for (const f of features) {
    const p = f.properties, k = p.title + '|' + p.src; if (seen.has(k) || !CAT[p.cat]) continue; seen.add(k);
    const item = document.createElement('div'); item.className = 'pop-item';
    const t = document.createElement('div'); t.className = 'pop-t'; t.textContent = p.title;
    t.style.borderLeftColor = CAT[p.cat].ramp[Math.min(Math.max(p.sev | 0, 1), 4) - 1];
    const s = document.createElement('div'); s.className = 'pop-s'; s.textContent = p.src + (p.sub ? ' · ' + p.sub : '');
    item.append(t, s); box.append(item);
    if (seen.size >= 6) break;
  }
  return box;
}

let ready = false;            // true while our own layers are on the map
function addLayers() {
  const sym = map.getStyle().layers.find(l => l.type === 'symbol'); firstSymbol = sym ? sym.id : undefined;
  map.addSource('wx', { type: 'geojson', data: EMPTY, attribution: 'NOAA, Harrington Weather' });
  map.addLayer({ id: 'wx-fill', type: 'fill', source: 'wx', paint: { 'fill-color': colorExpr(), 'fill-opacity': ['match', ['get', 'cat'], 'pop', 0.38, 0.55], 'fill-antialias': false } }, firstSymbol);
  map.addLayer({ id: 'wx-line', type: 'line', source: 'wx', filter: ['!=', ['get', 'cat'], 'pop'], paint: { 'line-color': colorExpr(), 'line-width': ['interpolate', ['linear'], ['get', 'sev'], 1, 0.6, 4, 2.2] } }, firstSymbol);
  setRaster('clouds', CLOUDS, 0.55, state.clouds && lead === 1);
  setRaster('radar', RADAR, 0.75, state.radar && lead === 1);
  loaded.radar = new Date(); ready = true;
}
map.on('load', () => {
  addLayers();
  map.on('click', 'wx-fill', ev => {
    const fs = map.queryRenderedFeatures(ev.point, { layers: ['wx-fill'] }).reverse();
    if (fs.length) {      // the scale follows the tap: the forecast with the most to say that has a chance, else the first
      const top = fs.find(f => f.properties.src === 'Harrington') || fs.find(f => /^\d+%/.test(f.properties.title)) || fs[0], n = /(\d+)%/.exec(top.properties.title);
      scalePick = top.properties.cat; scaleMark = { cat: scalePick, p: n ? Number(n[1]) : null, sev: top.properties.sev }; updateScale();
    }
    if (fs.length) new maplibregl.Popup({ maxWidth: '280px' }).setLngLat(ev.lngLat).setDOMContent(popupNode(fs)).addTo(map);
  });
  map.on('mouseenter', 'wx-fill', () => { map.getCanvas().style.cursor = 'pointer'; });
  map.on('mouseleave', 'wx-fill', () => { map.getCanvas().style.cursor = ''; });
  refreshAll();
  setInterval(refreshFast, 300000);   // radar, clouds, alerts: every 5 minutes
  setInterval(refreshSlow, 1800000);  // outlooks, hurricane cones, Harrington forecast: every 30 minutes
});

// ---------- coming back to the page ----------
// While the page is in the background (another tab or app), a phone or browser may take its graphics memory back. The map library
// then redraws the weather but not the map under it. The page is started again in that case, at the same place, zoom and day.
const RETURN_KEY = 'hw_return';
function restart() {
  if (document.visibilityState !== 'visible' || navigator.onLine === false) return;          // tried again on return or when online
  const c = map.getCenter();
  try {
    const last = JSON.parse(sessionStorage.getItem(RETURN_KEY) || 'null');
    if (last && Date.now() - last.t < 20000) return;                                         // never in a loop
    sessionStorage.setItem(RETURN_KEY, JSON.stringify({ t: Date.now(), lng: c.lng, lat: c.lat, zoom: map.getZoom(), lead, panel: !panel.classList.contains('hide'), use: true }));
  } catch (e) { return; }
  location.reload();
}
let lostGraphics = false, awaySince = 0;
map.on('webglcontextlost', () => { lostGraphics = true; setTimeout(restart, 1500); });
map.on('webglcontextrestored', restart);
window.addEventListener('online', () => { if (lostGraphics) restart(); });
function onReturn() {
  if (document.visibilityState !== 'visible') { awaySince = Date.now(); return; }
  if (lostGraphics) restart();
  else if (ready && awaySince && Date.now() - awaySince > 120000) refreshAll();              // away for a while: bring the weather up to date
}
document.addEventListener('visibilitychange', onReturn);
window.addEventListener('pageshow', onReturn);
function comeBack() {      // after such a restart: the view the person had
  try {
    const r = JSON.parse(sessionStorage.getItem(RETURN_KEY) || 'null'); if (!r || !r.use) return;
    sessionStorage.setItem(RETURN_KEY, JSON.stringify({ t: r.t }));
    if ([r.lng, r.lat, r.zoom].every(Number.isFinite) && Math.abs(r.lat) <= 85) map.jumpTo({ center: [r.lng, r.lat], zoom: r.zoom });
    panel.classList.toggle('hide', !r.panel);
    if (Number.isInteger(r.lead) && r.lead > 1 && r.lead <= LEADS) showLead(r.lead);
  } catch (e) { /* storage may be off */ }
}

// ---------- loading outside data (checked before use) ----------
async function getJSON(url) {
  const ctl = new AbortController(); const timer = setTimeout(() => ctl.abort(), 30000);
  try {
    const r = await fetch(url, { cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer', signal: ctl.signal });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return await r.json();
  } finally { clearTimeout(timer); }
}
const GEOM = new Set(['Polygon', 'MultiPolygon', 'GeometryCollection']);
function cleanFC(fc, keep) {
  if (!fc || fc.type !== 'FeatureCollection' || !Array.isArray(fc.features) || fc.features.length > MAX_FEATURES) throw new Error('unexpected data');
  const out = [];
  for (const f of fc.features) {
    if (!f || typeof f !== 'object' || !f.geometry || !GEOM.has(f.geometry.type)) continue;
    const p = keep(f.properties && typeof f.properties === 'object' ? f.properties : {});
    if (p) out.push({ type: 'Feature', geometry: f.geometry, properties: p });
  }
  return { type: 'FeatureCollection', features: out };
}
const str = v => typeof v === 'string' ? v.slice(0, 40) : '';
async function loadAlerts() {
  const u = 'https://mapservices.weather.noaa.gov/eventdriven/rest/services/WWA/watch_warn_adv/MapServer/1/query'
          + '?where=1%3D1&outFields=prod_type,expiration,onset,ends&returnGeometry=true&maxAllowableOffset=0.03&geometryPrecision=3&f=geojson';
  try {
    alertsFC = cleanFC(await getJSON(u), p => typeof p.prod_type === 'string' && p.prod_type.length <= 80
      ? { prod_type: p.prod_type, expiration: str(p.expiration), onset: str(p.onset), ends: str(p.ends) || str(p.expiration) } : null);
    loaded.alerts = new Date();
  } catch (e) { console.warn('alerts', e); }
}
// The outlook files also hold 'conditional intensity' areas (label CIG1, CIG2 ...), which are not chances.
const isChance = p => /^0?\.\d+$/.test(String(p.LABEL));
async function loadAhead() {
  // NOAA outlooks for the next two days, each with the time it is valid for.
  const spc = [['day2otlk_torn', 'tornado'], ['day2otlk_hail', 'hail'], ['day2otlk_wind', 'wind'], ['day2otlk_cat', 'tstm'], ['day3otlk_prob', 'any'], ['day3otlk_cat', 'tstm'], ['../exper/day4-8/day4prob', 'any'], ['../exper/day4-8/day5prob', 'any'], ['../exper/day4-8/day6prob', 'any']];
  const got = await Promise.all(spc.map(async ([file, kind]) => {
    try {
      const fc = cleanFC(await getJSON(`https://www.spc.noaa.gov/products/outlook/${file}.lyr.geojson`), p =>
        ((kind === 'tstm' ? p.LABEL === 'TSTM' : isChance(p)) && isFinite(Number(p.DN)) ? { dn: Number(p.DN), from: Date.parse(p.VALID_ISO), to: Date.parse(p.EXPIRE_ISO) } : null));
      return fc.features.map(f => ({ geometry: f.geometry, kind, ...f.properties }));
    } catch (e) { console.warn('spc', file, e); return []; }
  }));
  spcAhead = got.flat();
  // Weather Prediction Center: heavy-rain (flash flood) outlook, chance of 4 inches of snow or more, of a quarter inch of ice or more.
  const B = 'https://mapservices.weather.noaa.gov/vector/rest/services/';
  const wpc = [[1, 'rain'], [2, 'rain'], [3, 'rain'], [4, 'rain'], [1, 'snow'], [6, 'snow'], [11, 'snow'], [4, 'ice'], [9, 'ice'], [14, 'ice']];
  const res = await Promise.all(wpc.map(async ([id, kind]) => {
    try {
      const svc = kind === 'rain' ? 'hazards/wpc_precip_hazards' : 'precip/wpc_prob_winter_precip';
      const fc = cleanFC(await getJSON(`${B}${svc}/MapServer/${id}/query?where=1%3D1&outFields=dn,start_time,end_time&returnGeometry=true&maxAllowableOffset=0.03&geometryPrecision=3&f=geojson`), p => {
        const dn = Number(p.dn), z = s => Date.parse(str(s).replace(' ', 'T') + 'Z');
        if (!Number.isInteger(dn) || dn < 1 || dn > 4) return null;                       // 0 = under 10%
        const pct = kind === 'rain' ? ['at least 5%', 'at least 15%', 'at least 40%', 'at least 70%'][dn - 1] : ['10 to 39%', '40 to 69%', '70% or more'][dn - 1];
        if (!pct) return null;
        return { sev: dn, from: z(p.start_time), to: z(p.end_time), title: kind === 'rain' ? `Flash-flood rain outlook: ${pct} chance within 25 miles`
          : `${pct} chance of ${kind === 'snow' ? '4 inches of snow' : 'a quarter inch of ice'} or more in 24 hours` };
      });
      return fc.features.map(f => ({ geometry: f.geometry, kind, ...f.properties }));
    } catch (e) { console.warn('wpc', id, e); return []; }
  }));
  wpcAhead = res.flat();
}
async function loadSPC() {
  for (const k of ['tornado', 'hail', 'wind']) {
    const n = { tornado: 'torn', hail: 'hail', wind: 'wind' }[k];
    try { spcFC[k] = cleanFC(await getJSON(`https://www.spc.noaa.gov/products/outlook/day1otlk_${n}.lyr.geojson`), p => (isChance(p) ? { DN: Number(p.DN) } : null)); }
    catch (e) { console.warn('spc', k, e); }
  }
  // General thunderstorm area of the Day 1 outlook (label TSTM); it is drawn to include the severe-risk areas inside it.
  try { spcThunderFC = cleanFC(await getJSON('https://www.spc.noaa.gov/products/outlook/day1otlk_cat.lyr.geojson'), p => (p.LABEL === 'TSTM' ? { LABEL: 'TSTM' } : null)); }
  catch (e) { console.warn('spc', 'thunder', e); }
}
async function loadOursAhead() {
  try {
    const keys = new Set([...AHEAD].flatMap(c => ['2', '3', '4', '5'].map(k => c + k)));
    const fc = cleanFC(await getJSON('data/harrington_ahead.geojson'), p => {
      const pr = Number(p.p); return keys.has(p.cat) && isFinite(pr) && pr >= 0 && pr <= 1 ? { cat: p.cat, p: pr } : null;
    });
    const meta = await getJSON('data/harrington_ahead_meta.json');
    if (!meta || typeof meta !== 'object' || !meta.cats || typeof meta.cats !== 'object') throw new Error('unexpected data');
    for (const [k, w] of Object.entries(meta.cats)) if (!keys.has(k) || !w || ![w.from, w.to, w.made].every(x => typeof x === 'string' && isFinite(Date.parse(x)))) throw new Error('unexpected data');
    aheadFC = fc; aheadMeta = meta;
  } catch (e) { aheadFC = null; aheadMeta = null; }
}
async function loadPop() {
  try {
    if (!popCells) {
      const c = await getJSON('data/pop_cells.json');
      if (!Array.isArray(c) || c.length > MAX_FEATURES || !c.every(r => Array.isArray(r) && r.length >= 5 && r.length <= 12 && r.every(q => Array.isArray(q) && q.length === 2 && q.every(Number.isFinite)))) throw new Error('unexpected data');
      popCells = c.map(r => ({ type: 'Polygon', coordinates: [[...r, r[0]]] }));
    }
    const g = await getJSON('data/harrington_fine.json').catch(() => null), sets = {};
    if (g && g.sets && typeof g.sets === 'object') for (const [k, q] of Object.entries(g.sets))
      if (/^((fog|snow|rain|cold|heat|humid)[2-5]?|tornado|hail|sighail|wind)$/.test(k) && isFinite(Date.parse(q.from)) && Array.isArray(q.p) && q.p.length === popCells.length && q.p.every(x => Number.isInteger(x) && x >= -1 && x <= 100)) sets[k] = { from: Date.parse(q.from), p: q.p };
    fineData = sets;
    const d = await getJSON('data/noaa_pop.json');
    popData = d.periods.slice(0, 12).map(q => ({ from: Date.parse(q.from), to: Date.parse(q.to), p: q.p }));
    if (!popData.every(q => isFinite(q.from) && isFinite(q.to) && Array.isArray(q.p) && q.p.length === popCells.length && q.p.every(x => Number.isInteger(x) && x >= -1 && x <= 100))) throw new Error('unexpected data');
  } catch (e) { popData = null; console.warn('rain chance', e); }
}
async function loadNHC() {
  const base = 'https://mapservices.weather.noaa.gov/tropical/rest/services/tropical/NHC_tropical_weather/MapServer';
  try {
    const meta = await getJSON(base + '?f=json');
    const ids = (Array.isArray(meta.layers) ? meta.layers : []).filter(l => l && typeof l.name === 'string' && /Forecast Cone$/i.test(l.name) && Number.isInteger(l.id)).map(l => l.id).slice(0, 12);
    const feats = [];
    await Promise.all(ids.map(async id => {
      try {
        const fc = cleanFC(await getJSON(`${base}/${id}/query?where=1%3D1&outFields=*&returnGeometry=true&maxAllowableOffset=0.02&f=geojson`),
                           p => ({ stormname: typeof p.stormname === 'string' ? p.stormname : (typeof p.STORMNAME === 'string' ? p.STORMNAME : '') }));
        feats.push(...fc.features);
      } catch (e) { /* no storm in this slot */ }
    }));
    nhcFC = { type: 'FeatureCollection', features: feats };
  } catch (e) { console.warn('nhc', e); }
}
async function loadOurs() {
  try {
    const fc = cleanFC(await getJSON('data/harrington.geojson'), p => {
      const pr = Number(p.p);
      return CAT[p.cat] && CAT[p.cat].ours && isFinite(pr) && pr >= 0 && pr <= 1 ? { cat: p.cat, p: pr } : null;
    });
    const meta = await getJSON('data/harrington_meta.json');
    if (!meta || typeof meta !== 'object' || typeof meta.run !== 'string' || !isFinite(Date.parse(meta.run))) throw new Error('unexpected data');
    oursFC = fc; oursMeta = meta;
  } catch (e) { oursFC = null; oursMeta = null; }
}
async function refreshAll() { await Promise.all([loadOurs(), loadOursAhead(), loadPop(), loadAlerts(), loadSPC(), loadAhead(), loadNHC()].map(p => p.then(redraw))); }  // each source is drawn as soon as it is in
async function refreshFast() {
  if (!ready) return;
  setRaster('clouds', CLOUDS, 0.55, state.clouds && lead === 1); setRaster('radar', RADAR, 0.75, state.radar && lead === 1); loaded.radar = new Date();
  await loadAlerts(); redraw();
}
async function refreshSlow() { await Promise.all([loadSPC(), loadAhead(), loadNHC(), loadPop(), loadOurs(), loadOursAhead()]); redraw(); }

function updateStatus() {
  const t = d => d ? d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) : '—';
  updateDays();
  const want = CATS.filter(c => hasOurs(c) && state.cats[c.id].on && state.cats[c.id].src === 'ours');
  if (lead > 1) {
    let s = '';
    for (const c of want) { const w = aheadWindow(c.id, lead); s += `${c.name}: ` + (w ? `Harrington ${w.days}-day forecast, issued ${dateTime(w.made)}` : (c.id === 'snow' && !inSnowSeason(evening(lead).from) ? 'NOAA (Harrington snow is issued October to April)' : `NOAA, until the next Harrington forecast (about ${nextIssue()})`)) + ' · '; }
    $('status').textContent = s + 'Everything else: NOAA outlooks and alerts';
    return;
  }
  let s = `Radar ${t(loaded.radar)} · Alerts ${t(loaded.alerts)}`;
  const have = want.filter(c => oursWindow(c.id)), miss = want.filter(c => !oursWindow(c.id));
  if (have.length) s += ` · Harrington forecast issued ${new Date(Date.parse(oursMeta.run)).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })}`;
  const missN = miss.filter(c => c.noaa !== false);
  if (missN.length) s += ` · NOAA shown for ${missN.map(c => c.name.toLowerCase()).join(', ')} until the next Harrington forecast`;
  $('status').textContent = s;
}

// The evening after 'from' belongs to the day before in UTC terms; Harrington snow was tested October to April.
const inSnowSeason = from => { const m = new Date(+from - HOUR).getUTCMonth() + 1; return m >= 10 || m <= 4; };
function nextIssue() {   // the usual time the forecast of this range comes out: two days about 20:20 UTC, three to five days about 23:20 UTC
  const d = new Date(), mins = lead === 2 ? 20 * 60 + 20 : 23 * 60 + 20; d.setUTCHours(0, mins, 0, 0);
  if (+d < Date.now()) d.setTime(+d + DAY_MS);
  return d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
}
// ---------- the colour scale ----------
// Shows the first checked weather type that is on the map now. A tap on the map shows the scale of what was tapped, with its
// chance marked on it; a press on the scale goes to the next checked type that is on the map.
let scalePick = null, scaleMark = null, drawn = new Set();
const NOAA_ALERTS = ['notice', 'watch', 'warning', 'emergency'];
function scaleSteps(c) {
  if (c.id === 'pop') return { what: 'any rain or snow (0.01 inch or more), NOAA', white: '<15%', steps: ['15%', '25%', '55%', '75%'], at: [15, 25, 55, 75, 101] };
  if (c.id === 'tornado' && hasOurs(c) && state.cats[c.id].src === 'ours' && curWindow(c.id))
    return { what: 'chance of ' + OURS_WHAT.tornado + '. NOAA watches and warnings are drawn on top, in the 2nd and 3rd colour', white: '<2%', steps: ['2%', '5%', '10%', '30%'], at: [2, 5, 10, 30, 101] };
  if (within25(c.id) && lead === 1 && hasOurs(c) && state.cats[c.id].src === 'ours' && curWindow(c.id))
    return { what: 'chance of ' + oursWhat(c.id) + '. NOAA warnings are drawn on top', white: '<5%', steps: ['5%', '15%', '30%', '45%'], at: [5, 15, 30, 45, 101] };
  if (hasOurs(c) && state.cats[c.id].src === 'ours' && curWindow(c.id))
    return { what: 'chance of ' + OURS_WHAT[c.id], white: '<10%', steps: ['10%', '25%', '50%', '75%'], at: [10, 25, 50, 75, 101] };
  const o = { tornado: ['2%', '5%', '10%', '30%'], wind: ['5%', '15%', '30%', '45%'], hail: ['5%', '15%', '30%', '45%'] }[c.id];
  if (o) return { what: 'NOAA outlook: chance within 25 miles. Alerts use the same colours: watch, warning, emergency are the 2nd, 3rd and 4th', white: '<' + o[0], steps: o, at: [...o.map(parseFloat), 101] };
  if (c.id === 'rain' && lead > 1) return { what: 'NOAA flash-flood rain outlook: chance within 25 miles', white: '<5%', steps: ['5%', '15%', '40%', '70%'], at: [5, 15, 40, 70, 101] };
  if ((c.id === 'snow' || c.id === 'ice') && lead > 1) return { what: `NOAA: chance of ${c.id === 'snow' ? '4 inches of snow' : 'a quarter inch of ice'} or more in 24 hours. Alerts use the same colours`, white: '<10%', steps: ['10%', '40%', '70%', 'emergency'], at: null };
  return { what: 'NOAA alerts, from mild to severe (an advisory counts as a watch)', white: 'none', steps: NOAA_ALERTS, at: null };
}
function updateScale() {
  const list = CATS.filter(c => state.cats[c.id].on), box = $('scale');
  const c = (scalePick && list.find(x => x.id === scalePick)) || list.find(x => drawn.has(x.id)) || list[0];
  box.hidden = !c; if (!c) return;
  const s = scaleSteps(c), bar = $('scaleBar'); bar.replaceChildren();
  $('scaleName').textContent = c.name; $('scaleWhat').textContent = s.what;
  ['#ffffff', ...c.ramp].forEach((col, i) => {
    const d = document.createElement('div'), sw = document.createElement('i'), tx = document.createElement('span');
    sw.style.background = col; tx.textContent = i ? s.steps[i - 1] : s.white; d.append(sw, tx); bar.append(d);
  });
  const m = scaleMark && scaleMark.cat === c.id ? scaleMark : null;
  if (m) {
    const k = m.p !== null && s.at ? s.at.findIndex(x => m.p < x) : m.sev;                 // 0 = the white box
    const cell = bar.children[Math.max(0, Math.min(4, k))]; cell.classList.add('here');
    const tag = document.createElement('b'); tag.textContent = m.p !== null ? m.p + '%' : 'here'; cell.prepend(tag);
  }
}
$('scale').addEventListener('click', () => {
  const list = CATS.filter(c => state.cats[c.id].on && drawn.has(c.id)); if (!list.length) return;
  const now = list.findIndex(c => c.name === $('scaleName').textContent); scalePick = list[(now + 1) % list.length].id; scaleMark = null; updateScale();
});

// ---------- the day button: each press goes 1 -> 2 -> 3 -> 4 -> 5 -> 1 ----------
function updateDays() {
  const e = evening(lead), wd = e.from.toLocaleDateString([], { weekday: 'short', month: 'short', day: 'numeric' });
  $('daysN').textContent = lead === 1 ? '1 day' : `${lead} days`;
  $('daysT').textContent = lead === 1 ? 'Now and next 24 hours' : wd;
  document.querySelectorAll('#btnDays i').forEach((x, i) => x.classList.toggle('on', i < lead));
  $('btnDays').setAttribute('aria-label', `Showing ${lead} day${lead > 1 ? 's' : ''} ahead, ${$('daysT').textContent}. Press for ${lead % LEADS + 1}.`);
}
function showLead(n) {
  lead = n; scaleMark = null;
  for (const [id, on] of [['radar', state.radar], ['clouds', state.clouds]]) if (map.getLayer(id)) map.setLayoutProperty(id, 'visibility', on && lead === 1 ? 'visible' : 'none');
  document.querySelectorAll('.maplibregl-popup').forEach(x => x.remove());
  $('nowOnly').hidden = lead === 1; $('lyrRadar').disabled = $('lyrClouds').disabled = lead > 1;
  buildPanel(); redraw();
}

// ---------- panel ----------
function buildPanel() {
  const box = $('cats'); box.replaceChildren();
  for (const c of CATS) {
    const st = state.cats[c.id];
    const row = document.createElement('div'); row.className = 'row';
    const label = document.createElement('label'); label.className = 'name';
    const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = st.on;
    cb.addEventListener('change', () => { st.on = cb.checked; saveState(); redraw(); });
    const ramp = document.createElement('span'); ramp.className = 'ramp'; ramp.style.background = `linear-gradient(90deg, ${c.ramp.join(',')})`;
    label.append(cb, ramp, document.createTextNode(c.name));
    const seg = document.createElement('span'); seg.className = 'seg';
    for (const [val, text] of [['ours', 'Harrington'], ['noaa', 'NOAA']]) {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = text;
      if (val === 'ours' && !c.ours) { b.disabled = true; b.title = 'Not a Harrington win yet - NOAA used'; }
      else if (val === 'ours' && !hasOurs(c)) { b.disabled = true; b.title = 'The Harrington forecast of this is for 1 day; NOAA is used further ahead'; }
      if (val === 'ours' && c.ours && c.months) b.title = `Harrington forecast issued ${c.months}, the months it was tested in`;
      if (val === 'noaa' && c.noaa === false) { b.disabled = true; b.title = 'NOAA issues no forecast of this'; }
      if (val === (hasOurs(c) ? st.src : (c.noaa === false ? '' : 'noaa'))) b.classList.add('on');
      b.addEventListener('click', () => { if (b.disabled) return; st.src = val; saveState(); buildPanel(); redraw(); });
      seg.append(b);
    }
    row.append(label, seg); box.append(row);
  }
}
buildPanel(); updateDays();
$('btnDays').addEventListener('click', () => showLead(lead % LEADS + 1));
const rr = $('lyrRadar'), cc = $('lyrClouds');
rr.checked = state.radar; cc.checked = state.clouds;
rr.addEventListener('change', () => { state.radar = rr.checked; saveState(); if (map.getLayer('radar')) map.setLayoutProperty('radar', 'visibility', rr.checked && lead === 1 ? 'visible' : 'none'); });
cc.addEventListener('change', () => { state.clouds = cc.checked; saveState(); if (map.getLayer('clouds')) map.setLayoutProperty('clouds', 'visibility', cc.checked && lead === 1 ? 'visible' : 'none'); });
const panel = $('panel');
if (window.innerWidth < 600) panel.classList.add('hide');
$('btnLayers').addEventListener('click', () => panel.classList.toggle('hide'));
const about = $('about');
$('btnAbout').addEventListener('click', () => { about.hidden = false; });
$('btnAboutClose').addEventListener('click', () => { about.hidden = true; });
about.addEventListener('click', e => { if (e.target === about) about.hidden = true; });
comeBack();
