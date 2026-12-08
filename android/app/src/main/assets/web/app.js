'use strict';
// UI for the Android app. Kotlin (MainActivity) calls the window.on* functions below and
// exposes window.Android: pickPhoto(), setOptions(countryPrior, online), openUrl(url).

const $ = (id) => document.getElementById(id);
const COLORS = ['#dc2626', '#ea580c', '#7c3aed', '#0891b2', '#64748b'];
let map = null, layers = null, current = null;

function bridge() {
  return window.Android || { pickPhoto() {}, setOptions() {}, openUrl(u) { window.open(u, '_blank'); } };
}

function syncOptions() { bridge().setOptions($('opt-country').checked, $('opt-online').checked); }
$('opt-country').addEventListener('change', syncOptions);
$('opt-online').addEventListener('change', syncOptions);
$('pick').addEventListener('click', () => bridge().pickPhoto());
syncOptions();

function setStatus(text, cls) {
  const s = $('status');
  s.className = 'status ' + cls;
  $('status-text').textContent = text;
}

window.onEngineStatus = (msg, ready, failed) => {
  setStatus(msg, failed ? 'error' : ready ? 'ready' : 'loading');
  $('pick').disabled = !ready;
};
window.onBusy = (msg) => { setStatus(msg, 'loading'); $('pick').disabled = true; };
window.onError = (msg) => { setStatus('Something went wrong: ' + msg, 'error'); $('pick').disabled = false; };
window.onPreview = (dataUrl) => { const p = $('preview'); p.src = dataUrl; p.hidden = false; };
window.onAddress = (address) => {
  if (!current) return;
  $('address').textContent = address;
  $('address').hidden = false;
};

const fmtKm = (km) => km < 1 ? '<1 km' : km < 10 ? km.toFixed(1) + ' km' : Math.round(km).toLocaleString('en') + ' km';
const fmtPct = (p) => (p * 100).toFixed(p < 0.1 ? 1 : 0) + '%';
const gmaps = (lat, lon) => `https://www.google.com/maps/search/?api=1&query=${lat.toFixed(6)},${lon.toFixed(6)}`;
const gearth = (lat, lon) => `https://earth.google.com/web/@${lat.toFixed(6)},${lon.toFixed(6)},500a,8000d,35y,0h,60t,0r`;

window.onResult = (r) => {
  current = r;
  const exact = r.source === 'exif';
  const t = r.timingsMs || {};
  const total = Object.values(t).reduce((a, b) => a + b, 0);
  setStatus(`Done in ${(total / 1000).toFixed(1)} s. Choose another photo any time.`, 'ready');
  $('pick').disabled = false;

  $('badge').textContent = exact ? 'EXACT · GPS IN PHOTO' : 'AI ESTIMATE';
  $('badge').className = 'badge' + (exact ? ' exact' : '');
  $('place').textContent = r.place.label;
  $('address').hidden = true;
  $('coords').textContent = `${r.lat.toFixed(5)}, ${r.lon.toFixed(5)}` + (exact ? '' : `  ·  ±${fmtKm(r.radiusKm)}`);

  $('conf-wrap').hidden = exact;
  if (!exact) {
    const c = r.confidence;
    $('conf-bar').style.width = Math.max(3, c * 100) + '%';
    $('conf-bar').style.background = c >= 0.8 ? 'var(--ok)' : c >= 0.2 ? 'var(--warn)' : 'var(--bad)';
    $('hint').textContent = `${fmtPct(c)} model confidence — ${r.hint}`;
  }
  if (!exact && r.countries && r.countries.length) {
    $('countries').textContent = 'Country opinion (StreetCLIP): ' +
      r.countries.slice(0, 3).map((c) => `${c.name} ${fmtPct(c.p)}`).join(', ');
    $('countries').hidden = false;
  } else $('countries').hidden = true;

  const note = $('exif-note');
  const ph = r.photo || {};
  if (exact) {
    const g = r.regions[0];
    note.textContent = [ph.camera, ph.takenAt && 'taken ' + ph.takenAt].filter(Boolean).join(' · ') +
      ` — For comparison, the AI alone guessed: ${g.place.label} (${fmtPct(g.confidence)}).`;
  } else {
    note.textContent = 'No GPS data in this file (often removed by WhatsApp, Instagram, screenshots or the gallery app).';
  }
  note.hidden = false;
  $('result').hidden = false;

  document.querySelector('#regions-card h3').textContent =
    exact ? 'For comparison: what the AI guessed from the pixels' : 'Most likely regions';
  renderRegions(r);
  renderMap(r);
  $('result').scrollIntoView({ behavior: 'smooth', block: 'start' });
};

$('open-maps').addEventListener('click', () => current && bridge().openUrl(gmaps(current.lat, current.lon)));
$('open-earth').addEventListener('click', () => current && bridge().openUrl(gearth(current.lat, current.lon)));
$('copy').addEventListener('click', async () => {
  if (!current) return;
  const text = `${current.lat.toFixed(6)}, ${current.lon.toFixed(6)}`;
  try { await navigator.clipboard.writeText(text); $('copy').textContent = 'Copied!'; }
  catch (e) { $('copy').textContent = text; }
  setTimeout(() => { $('copy').textContent = 'Copy coordinates'; }, 2000);
});

function renderRegions(r) {
  const ol = $('regions');
  ol.innerHTML = '';
  r.regions.forEach((g, i) => {
    const li = document.createElement('li');
    const pct = document.createElement('span');
    pct.className = 'pct';
    pct.style.color = COLORS[i % COLORS.length];
    pct.textContent = fmtPct(g.confidence) + ' ';
    li.appendChild(pct);
    li.appendChild(document.createTextNode(g.place.label));
    const sub = document.createElement('span');
    sub.className = 'sub';
    sub.textContent = `${g.lat.toFixed(4)}, ${g.lon.toFixed(4)} · ±${fmtKm(g.radiusKm)}`;
    li.appendChild(sub);
    li.addEventListener('click', () => {
      map.flyTo([g.lat, g.lon], zoomFor(g.radiusKm));
      window.scrollTo({ top: $('map').offsetTop - 8, behavior: 'smooth' });
    });
    ol.appendChild(li);
  });
  $('regions-card').hidden = false;
}

function zoomFor(km) { return km > 300 ? 5 : km > 100 ? 6 : km > 40 ? 7 : km > 15 ? 9 : km > 5 ? 11 : 13; }

function renderMap(r) {
  $('map').hidden = false;
  if (!map) {
    map = L.map('map', { zoomControl: true, worldCopyJump: true });
    const streets = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
      { maxZoom: 19, attribution: '© OpenStreetMap contributors' });
    const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      { maxZoom: 18, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics' });
    streets.addTo(map);
    L.control.layers({ Streets: streets, Satellite: sat }, null, { collapsed: true }).addTo(map);
    L.control.scale().addTo(map);
  }
  if (layers) layers.remove();
  layers = L.layerGroup().addTo(map);

  if (r.heat && r.heat.length && L.heatLayer) {
    const top = Math.max(...r.heat.map((h) => h[2])) || 1;
    L.heatLayer(r.heat.map((h) => [h[0], h[1], h[2] / top]), { radius: 18, blur: 14, minOpacity: 0.25 }).addTo(layers);
  }
  r.regions.forEach((g, i) => {
    const color = COLORS[i % COLORS.length];
    L.circle([g.lat, g.lon], { radius: Math.max(g.radiusKm, 1) * 1000, color, weight: 2, fillOpacity: 0.08 }).addTo(layers);
    L.circleMarker([g.lat, g.lon], { radius: i === 0 ? 8 : 6, color: '#fff', weight: 2, fillColor: color, fillOpacity: 1 })
      .bindPopup(`<b>#${i + 1} · ${fmtPct(g.confidence)}</b><br>${escapeHtml(g.place.label)}<br>±${fmtKm(g.radiusKm)}`)
      .addTo(layers);
  });
  const pin = L.divIcon({ className: 'pin', html: r.source === 'exif' ? '📸' : '📍', iconSize: [30, 30], iconAnchor: [15, 28] });
  L.marker([r.lat, r.lon], { icon: pin }).bindPopup(escapeHtml(r.place.label)).addTo(layers);
  setTimeout(() => {
    map.invalidateSize();
    map.setView([r.lat, r.lon], r.source === 'exif' ? 13 : zoomFor(r.radiusKm));
  }, 50);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
