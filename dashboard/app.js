// Urban growth dashboard: STAC catalogue -> Parquet tables (DuckDB-WASM) -> H3 hexagons (h3-js) on MapLibre.
import * as duckdb from "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.29.0/+esm";

const CATALOG = "https://pub-8482edc687634c34b8d7dcae8683aef2.r2.dev/ugm/stac/catalog.json";
const STAC_BROWSER = "https://radiantearth.github.io/stac-browser/#/external/";
const BASEMAP = "https://tiles.openfreemap.org/styles/positron";
const RAMP = ["#E5F5EF", "#A8DDC9", "#52B69A", "#1F7F86", "#163E5C"];
const GAIN = "#A21CAF";
const LOSS = "#0891B2";
const NONE = "#E8ECEF";
const DENSE = "#D97706";
const THRESHOLD = 0.2; // share change counted as gained or lost, as in `ugm change`
const MIN_LAND = 100; // land pixels (0.01 km2) needed to colour a hexagon
const DENSE_RATIO = 2; // densified must outnumber thinned this many times to be shown
const DENSE_MIN = 50;

const state = { cities: [], city: null, view: "month", month: null, unit: null, unitNames: new Map(), sort: { key: "v", dir: -1 } };
const files = new Map(); // url -> promise of registered file name
const boundaries = new Map(); // cell_id -> ring
const perCity = new Map(); // city key -> { change, units, growth }
let map;
let popup;
let renderToken = 0;

const $ = (id) => document.getElementById(id);
const pct = (v) => (v == null || Number.isNaN(v) ? "–" : `${Math.round(v * 100)}%`);
const km2 = (v) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(1)} km²`;
const monthName = (m, short = false) =>
  new Date(`${m}-01T00:00:00Z`).toLocaleDateString("en-GB", {
    month: short ? "short" : "long", year: "numeric", timeZone: "UTC",
  });
const monthIndex = (m) => Number(m.slice(0, 4)) * 12 + Number(m.slice(5, 7)) - 1;

function setStatus(text, error = false) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("error", error);
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json();
}

const links = (obj, base, rel) => (obj.links || []).filter((l) => l.rel === rel).map((l) => new URL(l.href, base).href);

// ---------- catalogue ----------

async function loadCatalog() {
  const cat = await getJSON(CATALOG);
  const cities = await Promise.all(links(cat, CATALOG, "child").map(async (url) => {
    const col = await getJSON(url);
    const key = col.id.replace(/^ugm-/, "");
    const items = await Promise.all(links(col, url, "item").map((u) => getJSON(u)));
    const months = items.map((it) => ({
      month: it.id.slice(key.length + 1),
      share: it.properties["ugm:builtup_share_land"] ?? it.properties["ugm:builtup_share"],
      usable: it.properties["ugm:usable"] !== false,
      tif: it.assets?.builtup?.href,
    })).sort((a, b) => a.month.localeCompare(b.month));
    const a = col.assets || {};
    const win = a.change?.href.match(/_(\d{4}-\d{2})_(\d{4}-\d{2})\.parquet$/);
    return {
      key,
      name: (col.title || key).replace(/ monthly built-up$/, ""),
      bbox: col.extent.spatial.bbox[0],
      months,
      h3: a.h3?.href,
      admin: a.admin?.href,
      units: a.admin_units?.href,
      change: win ? { url: a.change.href, from: win[1], to: win[2] } : null,
      growth: a.growth && a.growth_model ? { url: a.growth.href, model: a.growth_model.href, auc: a.growth["ugm:auc"] } : null,
    };
  }));
  return cities;
}

// ---------- DuckDB ----------

let dbReady;
function duck() {
  dbReady ??= (async () => {
    const bundle = await duckdb.selectBundle(duckdb.getJsDelivrBundles());
    const workerUrl = URL.createObjectURL(
      new Blob([`importScripts("${bundle.mainWorker}");`], { type: "text/javascript" }),
    );
    const db = new duckdb.AsyncDuckDB(new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING), new Worker(workerUrl));
    await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
    URL.revokeObjectURL(workerUrl);
    return { db, conn: await db.connect() };
  })();
  return dbReady;
}

// Whole file fetched once and registered in memory; tables are small (a few MB).
function parquet(url) {
  if (!files.has(url)) {
    const name = `t${files.size}.parquet`;
    files.set(url, (async () => {
      const [{ db }, r] = await Promise.all([duck(), fetch(url)]);
      if (!r.ok) throw new Error(`${r.status} ${url}`);
      await db.registerFileBuffer(name, new Uint8Array(await r.arrayBuffer()));
      return name;
    })());
  }
  return files.get(url);
}

async function query(sql) {
  const { conn } = await duck();
  return (await conn.query(sql)).toArray().map((r) => r.toJSON());
}

async function columns(name) {
  return new Set((await query(`DESCRIBE SELECT * FROM '${name}'`)).map((r) => r.column_name));
}

async function shareExpr(name) {
  return (await columns(name)).has("builtup_share_land") ? "builtup_share_land" : "builtup_share";
}

async function monthCells(city, month) {
  const f = await parquet(city.h3);
  const cols = await columns(f);
  const share = cols.has("builtup_share_land") ? "builtup_share_land" : "builtup_share";
  const land = cols.has("n_land") ? `AND n_land >= ${MIN_LAND}` : "";
  return query(`SELECT cell_id, CAST(${share} AS DOUBLE) AS v FROM '${f}'
    WHERE CAST(month AS VARCHAR) LIKE '${month}%' ${land} AND ${share} IS NOT NULL AND NOT isnan(${share})`);
}

async function changeData(city) {
  const c = perCity.get(city.key) || {};
  perCity.set(city.key, c);
  if (!city.change) return null;
  c.change ??= (async () => {
    const f = await parquet(city.change.url);
    const cols = await columns(f);
    const flags = cols.has("densified") ? "densified AS up, thinned AS down" : "false AS up, false AS down";
    const rows = await query(`SELECT cell_id, lat, lon, CAST(builtup_delta AS DOUBLE) AS d,
      confirmed AS c, CAST(builtup_km2_confirmed AS DOUBLE) AS k, ${flags} FROM '${f}'`);
    let gained = 0;
    let lost = 0;
    let net = 0;
    let densified = 0;
    let thinned = 0;
    for (const r of rows) {
      r.cls = r.c && r.d > THRESHOLD ? 1 : r.c && r.d < -THRESHOLD ? 2 : 0;
      if (r.cls === 1) gained += 1;
      if (r.cls === 2) lost += 1;
      if (r.up) densified += 1;
      if (r.down) thinned += 1;
      net += r.k || 0;
    }
    // Densification shown only when it clearly exceeds thinning; a balance of the two is radar noise.
    const dense = densified >= DENSE_MIN && densified >= DENSE_RATIO * thinned;
    if (dense) for (const r of rows) if (r.cls === 0 && r.up) r.cls = 3;
    return { rows, gained, lost, net, densified, thinned, dense };
  })();
  return c.change;
}

async function unitData(city) {
  const c = perCity.get(city.key) || {};
  perCity.set(city.key, c);
  c.units ??= getJSON(city.units);
  return c.units;
}

async function unitRows(city, month) {
  const f = await parquet(city.admin);
  const share = await shareExpr(f);
  return query(`SELECT admin_id, admin_name, CAST(${share} AS DOUBLE) AS v FROM '${f}'
    WHERE CAST(month AS VARCHAR) LIKE '${month}%'`);
}

// ---------- geometry ----------

function ring(cell) {
  if (!boundaries.has(cell)) boundaries.set(cell, h3.cellToBoundary(cell, true));
  return boundaries.get(cell);
}

function hexCollection(rows, prop) {
  return {
    type: "FeatureCollection",
    features: rows.map((r) => ({
      type: "Feature",
      properties: { cell: r.cell_id, v: r[prop], k: r.k ?? null },
      geometry: { type: "Polygon", coordinates: [ring(r.cell_id)] },
    })),
  };
}

function polygons(g) {
  if (!g) return [];
  if (g.type === "Polygon") return [g.coordinates];
  if (g.type === "MultiPolygon") return g.coordinates;
  if (g.type === "GeometryCollection") return g.geometries.flatMap(polygons);
  return [];
}

function inRing(x, y, r) {
  let inside = false;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
    const [xi, yi] = r[i];
    const [xj, yj] = r[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

const inPolygon = (x, y, p) => inRing(x, y, p[0]) && !p.slice(1).some((h) => inRing(x, y, h));

function bounds(polys) {
  const b = [Infinity, Infinity, -Infinity, -Infinity];
  for (const p of polys) for (const [x, y] of p[0]) {
    b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y);
    b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y);
  }
  return b;
}

// Confirmed km2 and densified cell count per unit, cells assigned by centre as in `ugm admin`.
async function unitGrowth(city) {
  const c = perCity.get(city.key) || {};
  perCity.set(city.key, c);
  c.growth ??= (async () => {
    const [units, change] = await Promise.all([unitData(city), changeData(city)]);
    const out = new Map();
    if (!change) return out;
    const shapes = units.features.map((f) => {
      const polys = polygons(f.geometry);
      return { id: f.properties.admin_id, polys, b: bounds(polys) };
    });
    for (const r of change.rows) {
      if (!r.k && r.cls !== 3) continue;
      const s = shapes.find(({ polys, b }) => r.lon >= b[0] && r.lon <= b[2] && r.lat >= b[1] && r.lat <= b[3]
        && polys.some((p) => inPolygon(r.lon, r.lat, p)));
      if (!s) continue;
      const u = out.get(s.id) || { k: 0, dense: 0 };
      u.k += r.k || 0;
      if (r.cls === 3) u.dense += 1;
      out.set(s.id, u);
    }
    return out;
  })();
  return c.growth;
}

// ---------- map ----------

const rampStep = ["step", ["get", "v"], RAMP[0], 0.2, RAMP[1], 0.4, RAMP[2], 0.6, RAMP[3], 0.8, RAMP[4]];
const changeColour = ["match", ["get", "v"], 1, GAIN, 2, LOSS, 3, DENSE, NONE];
const NEXT = ["#F7E8F8", "#E7A6EE", "#C026D3", "#701A75"];
const nextColour = ["match", ["get", "v"], 0, NEXT[0], 1, NEXT[1], 2, NEXT[2], NEXT[3]];
const MIN_AUC = 0.7; // below this the growth model is not shown
const hasNext = (city) => Boolean(city.growth) && !(city.growth.auc < MIN_AUC);
const MIN_OPEN = 100; // open pixels (0.01 km2) needed to show a hexagon in the growth view
const empty = { type: "FeatureCollection", features: [] };

function initMap() {
  map = new maplibregl.Map({
    container: "map",
    style: BASEMAP,
    center: [72.92, 19.1], // replaced by the first city's box once the catalogue arrives
    zoom: 9,
    attributionControl: { compact: true },
  });
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
  popup = new maplibregl.Popup({ closeButton: true, maxWidth: "240px" });
  return new Promise((resolve) => map.on("load", () => {
    const firstSymbol = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
    map.addSource("hex", { type: "geojson", data: empty });
    map.addSource("units", { type: "geojson", data: empty, promoteId: "admin_id" });
    map.addLayer({ id: "hex-fill", type: "fill", source: "hex",
      paint: { "fill-color": rampStep, "fill-opacity": 0.8 } }, firstSymbol);
    map.addLayer({ id: "unit-fill", type: "fill", source: "units",
      paint: { "fill-color": rampStep, "fill-opacity": 0.75 } }, firstSymbol);
    map.addLayer({ id: "unit-line", type: "line", source: "units",
      paint: { "line-color": "#FFFFFF", "line-width": 1.5 } }, firstSymbol);
    map.addLayer({ id: "unit-selected", type: "line", source: "units", filter: ["==", ["get", "admin_id"], ""],
      paint: { "line-color": "#0F172A", "line-width": 3 } }, firstSymbol);
    for (const id of ["hex-fill", "unit-fill"]) {
      map.on("mouseenter", id, () => { map.getCanvas().style.cursor = "pointer"; });
      map.on("mouseleave", id, () => { map.getCanvas().style.cursor = ""; });
    }
    map.on("click", "hex-fill", (e) => hexPopup(e.features[0].properties, e.lngLat));
    map.on("click", "unit-fill", (e) => selectUnit(e.features[0].properties.admin_id, e.lngLat));
    resolve();
  }));
}

function showLayers(view) {
  const hex = view === "districts" ? "none" : "visible";
  const units = view === "districts" ? "visible" : "none";
  map.setLayoutProperty("hex-fill", "visibility", hex);
  for (const id of ["unit-fill", "unit-line", "unit-selected"]) map.setLayoutProperty(id, "visibility", units);
  map.setPaintProperty("hex-fill", "fill-color",
    view === "change" ? changeColour : view === "next" ? nextColour : rampStep);
  map.setPaintProperty("hex-fill", "fill-opacity", view === "change" ? 0.85 : 0.8);
}

function hexPopup(p, at) {
  let html;
  if (state.view === "next") {
    const label = ["Lower than average", "Around average", "High", "Very high"][p.v];
    html = `<div class="pop-title">${label}</div>
      <div class="pop-line">${p.k.toFixed(1)} times the city average</div>`;
  } else if (state.view === "change") {
    const c = state.city.change;
    const what = ["No confirmed change", "New built-up land", "Built-up land lost", "Already built-up, now denser"][p.v];
    const amount = p.v === 3
      ? '<div class="pop-line">Stronger radar return: likely taller or more tightly packed buildings</div>'
      : p.v && p.k ? `<div class="pop-line">${km2(p.k)}</div>` : "";
    html = `<div class="pop-title">${what}</div>${amount}
      <div class="pop-line">${monthName(c.from, true)} to ${monthName(c.to, true)}</div>`;
  } else {
    html = `<div class="pop-title">${pct(p.v)} built-up</div>
      <div class="pop-line">Share of land in this hexagon, ${monthName(state.month)}</div>`;
  }
  popup.setLngLat(at).setHTML(html).addTo(map);
}

// ---------- panels ----------

function renderCities() {
  const nav = $("cities");
  nav.replaceChildren(...state.cities.map((c) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = c.name;
    b.setAttribute("aria-pressed", String(c === state.city));
    b.addEventListener("click", () => setCity(c));
    return b;
  }));
}

function renderViews() {
  for (const b of $("views").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b.dataset.view === state.view));
    const off = (b.dataset.view === "districts" && !(state.city.admin && state.city.units))
      || (b.dataset.view === "change" && !state.city.change)
      || (b.dataset.view === "next" && !hasNext(state.city));
    b.disabled = off;
    b.title = !off ? ""
      : b.dataset.view === "next" && state.city.growth
        ? `Not shown for ${state.city.name}: growth there follows large planned projects, which past patterns do not predict well`
        : `Not available for ${state.city.name}`;
  }
  for (const v of ["month", "change", "next", "districts"]) $(`pane-${v}`).hidden = v !== state.view;
}

function renderMonthOptions() {
  for (const id of ["month-select", "d-month-select"]) {
    const sel = $(id);
    sel.replaceChildren(...[...state.city.months].reverse().map((m) => {
      const o = document.createElement("option");
      o.value = m.month;
      o.textContent = monthName(m.month) + (m.usable ? "" : " (partial)");
      return o;
    }));
    sel.value = state.month;
  }
}

function renderChart() {
  const svg = $("chart");
  const W = svg.clientWidth || 340;
  const H = 150;
  const pad = { l: 34, r: 8, t: 10, b: 22 };
  const pts = state.city.months.filter((m) => m.share != null);
  if (!pts.length) { svg.replaceChildren(); return; }
  // Gaps of more than one month take 3 steps, drawn dashed.
  let x = 0;
  const xs = pts.map((p, i) => {
    if (i) x += monthIndex(p.month) - monthIndex(pts[i - 1].month) > 1 ? 3 : 1;
    return x;
  });
  const top = Math.ceil(Math.max(...pts.map((p) => p.share)) * 10.5) / 10; // next 10% step
  const sx = (v) => pad.l + (v / Math.max(x, 1)) * (W - pad.l - pad.r);
  const sy = (v) => pad.t + (1 - v / top) * (H - pad.t - pad.b);
  const parts = [];
  for (const t of [0, top / 2, top]) {
    parts.push(`<line x1="${pad.l}" x2="${W - pad.r}" y1="${sy(t)}" y2="${sy(t)}" stroke="#EDF1F5"/>`,
      `<text x="${pad.l - 6}" y="${sy(t) + 4}" text-anchor="end" font-size="11" fill="#556274">${Math.round(t * 100)}%</text>`);
  }
  let lastYear = "";
  pts.forEach((p, i) => {
    const y = p.month.slice(0, 4);
    if (y !== lastYear) {
      parts.push(`<text x="${sx(xs[i])}" y="${H - 6}" text-anchor="middle" font-size="11" fill="#556274">${y}</text>`);
      lastYear = y;
    }
    if (i) {
      const dashed = xs[i] - xs[i - 1] > 1 ? ' stroke-dasharray="3 4" stroke-width="1.5"' : ' stroke-width="2"';
      parts.push(`<line x1="${sx(xs[i - 1])}" y1="${sy(pts[i - 1].share)}" x2="${sx(xs[i])}" y2="${sy(p.share)}" stroke="#1F7F86"${dashed}/>`);
    }
  });
  pts.forEach((p, i) => {
    const on = p.month === state.month;
    parts.push(`<circle class="dot" data-month="${p.month}" cx="${sx(xs[i])}" cy="${sy(p.share)}" r="${on ? 6 : 3.5}"
      fill="${on ? "#163E5C" : "#1F7F86"}" stroke="#FFFFFF" stroke-width="${on ? 2 : 0}"><title>${monthName(p.month)}: ${pct(p.share)}</title></circle>`);
  });
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = parts.join("");
  for (const c of svg.querySelectorAll(".dot")) c.addEventListener("click", () => setMonth(c.dataset.month));
}

function renderLinks() {
  const city = state.city;
  const m = city.months.find((x) => x.month === state.month);
  const files = [
    [m?.tif, `Built-up map, ${monthName(state.month)}`, "GeoTIFF, 10 m pixels: 1 built-up, 0 not built-up"],
    [city.h3, "Hexagon statistics, all months", "Parquet, one row per hexagon and month"],
    [city.admin, "District statistics, all months", "Parquet, one row per district and month"],
    [city.units, "District boundaries", "GeoJSON"],
    [city.change?.url, city.change ? `Change, ${monthName(city.change.from, true)} to ${monthName(city.change.to, true)}` : "",
      "Parquet, one row per hexagon, with radar confirmation"],
  ].filter(([href]) => href);
  $("dl-city").textContent = city.name;
  $("dl-list").replaceChildren(...files.map(([href, label, info]) => {
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = href;
    a.textContent = label;
    a.setAttribute("download", "");
    const span = document.createElement("span");
    span.textContent = info;
    li.append(a, span);
    return li;
  }));
  $("stac-json").href = CATALOG;
  $("stac-browse").href = STAC_BROWSER + CATALOG.replace(/^https:\/\//, "");
}

async function renderMonth(token) {
  const city = state.city;
  const m = city.months.find((x) => x.month === state.month);
  $("m-share").textContent = pct(m?.share);
  $("m-share-note").textContent = `${monthName(state.month)}${m?.usable ? "" : ", partly cloudy"}`;
  renderChart();
  const [rows, change] = await Promise.all([monthCells(city, state.month), changeData(city)]);
  if (token !== renderToken) return;
  $("m-growth").textContent = change ? km2(change.net) : "–";
  $("m-growth-label").textContent = change
    ? `Confirmed growth, ${monthName(city.change.from, true)} to ${monthName(city.change.to, true)}`
    : "Confirmed growth";
  map.getSource("hex").setData(hexCollection(rows, "v"));
}

async function renderChange(token) {
  const city = state.city;
  const change = await changeData(city);
  if (token !== renderToken || !change) return;
  const span = `${monthName(city.change.from, true)} to ${monthName(city.change.to, true)}`;
  $("c-label").textContent = `Confirmed growth, ${span}`;
  $("c-net").textContent = km2(change.net);
  $("c-text").textContent = `${change.gained.toLocaleString("en-GB")} hexagons gained built-up land and `
    + `${change.lost.toLocaleString("en-GB")} lost it, each confirmed by radar.`;
  $("key-dense").hidden = !change.dense;
  $("c-dense").hidden = !change.dense;
  $("c-dense").textContent = change.dense
    ? `Most change here is upward rather than outward: ${change.densified.toLocaleString("en-GB")} hexagons that were `
      + `already built-up got denser, against ${change.thinned.toLocaleString("en-GB")} that thinned out.`
    : "";
  map.getSource("hex").setData(hexCollection(change.rows.map((r) => ({ ...r, v: r.cls })), "v"));
}

async function growthData(city) {
  const c = perCity.get(city.key) || {};
  perCity.set(city.key, c);
  c.next ??= (async () => {
    const [f, model] = await Promise.all([parquet(city.growth.url), getJSON(city.growth.model)]);
    const rows = await query(`SELECT cell_id, CAST(growth_prob AS DOUBLE) AS p FROM '${f}' WHERE n_open >= ${MIN_OPEN}`);
    const rate = model.growth_rate;
    for (const r of rows) {
      r.k = r.p / rate;
      r.v = r.k >= 4 ? 3 : r.k >= 2 ? 2 : r.k >= 0.5 ? 1 : 0;
    }
    return { rows, model };
  })();
  return c.next;
}

async function renderNext(token) {
  const city = state.city;
  const { rows, model } = await growthData(city);
  if (token !== renderToken) return;
  const top = rows.filter((r) => r.v === 3).length;
  $("n-text").textContent = `Each hexagon's open land compared with the ${city.name} average. `
    + `${top.toLocaleString("en-GB")} hexagons are four times the average or more.`;
  const auc = model.test?.auc_full;
  $("n-check").textContent = auc
    ? `Checked on parts of the city the model did not learn from: it ranked real growth correctly about ${Math.round(auc * 10)} times in 10.`
    : "";
  map.getSource("hex").setData(hexCollection(rows, "v"));
}

async function renderDistricts(token) {
  const city = state.city;
  const [units, rows, growth] = await Promise.all([unitData(city), unitRows(city, state.month), unitGrowth(city)]);
  if (token !== renderToken) return;
  const share = new Map(rows.map((r) => [r.admin_id, r.v]));
  state.unitNames = new Map(rows.map((r) => [r.admin_id, r.admin_name]));
  const data = {
    ...units,
    features: units.features.map((f) => ({ ...f, properties: { ...f.properties, v: share.get(f.properties.admin_id) ?? null } })),
  };
  map.getSource("units").setData(data);
  map.setFilter("unit-selected", ["==", ["get", "admin_id"], state.unit || ""]);
  $("d-title").textContent = city.key === "mumbai" ? "Sub-districts (talukas)" : "Sub-counties";
  $("d-text").textContent = city.change
    ? `Built-up share of land in the chosen month, and growth confirmed by radar between ${monthName(city.change.from, true)} and ${monthName(city.change.to, true)}.`
    : "Built-up share of land in the chosen month.";
  const change = city.change ? await changeData(city) : null;
  if (token !== renderToken) return;
  const dense = Boolean(change?.dense);
  $("d-table").tHead.rows[0].cells[3].hidden = !dense;
  const items = rows.map((r) => {
    const u = growth.get(r.admin_id);
    return { ...r, name: r.admin_name, g: u && Math.abs(u.k) >= 0.05 ? u.k : null, dense: u?.dense || null };
  });
  const { key, dir } = state.sort.key === "dense" && !dense ? { key: "v", dir: -1 } : state.sort;
  items.sort((a, b) => {
    const x = a[key];
    const y = b[key];
    if (x == null || y == null) return x == null ? (y == null ? 0 : 1) : -1; // blanks last
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * dir;
  });
  for (const th of $("d-table").tHead.rows[0].cells) {
    const k = th.querySelector("button").dataset.key;
    th.setAttribute("aria-sort", k === key ? (dir > 0 ? "ascending" : "descending") : "none");
  }
  $("d-table").tBodies[0].replaceChildren(...items.map((r) => {
    const tr = document.createElement("tr");
    tr.tabIndex = 0;
    tr.classList.toggle("selected", r.admin_id === state.unit);
    const { g } = r;
    tr.innerHTML = `<td></td><td class="num">${pct(r.v)}</td>`
      + `<td class="num${g > 0 ? " gain" : ""}">${g == null ? "–" : km2(g)}</td>`
      + (dense ? `<td class="num dense">${r.dense || "–"}</td>` : "");
    tr.cells[0].textContent = r.admin_name;
    const pick = () => selectUnit(r.admin_id);
    tr.addEventListener("click", pick);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    return tr;
  }));
}

async function render() {
  const token = ++renderToken;
  renderViews();
  renderLinks();
  showLayers(state.view);
  popup.remove();
  setStatus("Loading data…");
  try {
    if (state.view === "month") await renderMonth(token);
    else if (state.view === "change") await renderChange(token);
    else if (state.view === "next") await renderNext(token);
    else await renderDistricts(token);
    if (token === renderToken) setStatus("");
  } catch (err) {
    console.error(err);
    if (token === renderToken) setStatus("Data could not be loaded. Please try again later.", true);
  }
}

// ---------- state changes ----------

function defaultMonth(city) {
  const usable = city.months.filter((m) => m.usable);
  return (usable.at(-1) || city.months.at(-1))?.month;
}

function setCity(city) {
  if (city === state.city) return;
  state.city = city;
  state.unit = null;
  if (!city.months.some((m) => m.month === state.month)) state.month = defaultMonth(city);
  if ((state.view === "districts" && !(city.admin && city.units)) || (state.view === "change" && !city.change)
    || (state.view === "next" && !hasNext(city))) {
    state.view = "month";
  }
  renderCities();
  renderMonthOptions();
  map.fitBounds(city.bbox, { padding: 20, duration: 0 });
  render();
}

function setMonth(month) {
  state.month = month;
  $("month-select").value = month;
  $("d-month-select").value = month;
  render();
}

function selectUnit(id, at) {
  state.unit = id;
  map.setFilter("unit-selected", ["==", ["get", "admin_id"], id]);
  for (const tr of $("d-table").tBodies[0].rows) {
    tr.classList.toggle("selected", tr.cells[0].textContent === nameOf(id));
  }
  if (at) {
    const row = [...$("d-table").tBodies[0].rows].find((tr) => tr.classList.contains("selected"));
    row?.scrollIntoView({ block: "nearest" });
  }
}

function nameOf(id) {
  return state.unitNames.get(id);
}

// ---------- start ----------

async function main() {
  // Engine, basemap and catalogue load side by side; the first city's tables are fetched
  // as soon as their URLs are known.
  duck().catch((err) => console.error(err));
  const mapReady = initMap();
  try {
    state.cities = await loadCatalog();
    const first = state.cities[0];
    for (const url of [first.h3, first.change?.url]) if (url) parquet(url).catch(() => {});
  } catch (err) {
    console.error(err);
    setStatus("The data catalogue could not be loaded. Please try again later.", true);
    return;
  }
  state.city = state.cities[0];
  state.month = defaultMonth(state.city);
  $("ramp").innerHTML = RAMP.map((c) => `<span style="background:${c}"></span>`).join("");
  renderCities();
  renderMonthOptions();
  for (const b of $("views").querySelectorAll("button")) {
    b.addEventListener("click", () => { state.view = b.dataset.view; render(); });
  }
  $("month-select").addEventListener("change", (e) => setMonth(e.target.value));
  $("d-month-select").addEventListener("change", (e) => setMonth(e.target.value));
  const dlg = $("downloads");
  for (const b of document.querySelectorAll("[data-open-downloads]")) b.addEventListener("click", () => dlg.showModal());
  $("dl-close").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); }); // backdrop
  for (const b of $("d-table").querySelectorAll("button.sort")) {
    b.addEventListener("click", () => {
      const k = b.dataset.key;
      const first = k === "name" ? 1 : -1; // names A to Z, numbers high to low
      state.sort = { key: k, dir: state.sort.key === k ? -state.sort.dir : first };
      render();
    });
  }
  window.addEventListener("resize", () => { if (state.view === "month") renderChart(); });
  await mapReady;
  map.fitBounds(state.city.bbox, { padding: 20, duration: 0 });
  render();
}

main();
