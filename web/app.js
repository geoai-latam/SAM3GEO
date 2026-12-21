const COLOR = { edificacion: "#f2c230", piscina: "#3fd0e0", cancha: "#e05bd0" };
const NOMBRE = { edificacion: "Edificaciones", piscina: "Piscinas", cancha: "Canchas" };
const fmt = (x, d = 2) => x == null || Number.isNaN(x) ? "—" : x.toLocaleString("es-CO", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x) => x == null ? "—" : Math.round(x * 100) + " %";
let META, actual, modoEdif = "texto", umbral = 0, datosSam = null, datosRef = null, revelando = null;
const visibles = { edificacion: true, piscina: true, cancha: true };

const mapa = new maplibregl.Map({
  container: "mapa",
  style: { version: 8, sources: { esri: { type: "raster", tileSize: 256, maxzoom: 19,
    tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
    attribution: "Esri, Maxar, Earthstar Geographics" } },
    layers: [{ id: "esri", type: "raster", source: "esri", paint: { "raster-saturation": -0.6, "raster-opacity": 0.6 } }] },
  center: [-76.55, 3.40], zoom: 16, attributionControl: { compact: true },
});
mapa.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");

function filtroSam() {
  const clases = Object.keys(visibles).filter((c) => visibles[c]);
  return ["all", [">=", ["coalesce", ["get", "confianza"], 1], umbral], ["in", ["get", "clase"], ["literal", clases]],
    ["any", ["all", ["==", ["get", "clase"], "edificacion"], ["==", ["get", "modo"], modoEdif]],
            ["all", ["!=", ["get", "clase"], "edificacion"], ["==", ["get", "modo"], "texto"]]]];
}

function cifras() {
  const r = META.resumen;
  const pisSam = META.teselas.reduce((a, t) => a + ((t.sam3.texto || {}).piscina || 0), 0);
  const pisRef = META.teselas.reduce((a, t) => a + (t.referencia.piscina || 0), 0);
  const hil = META.teselas.find((t) => t.id === "casas-en-hilera").metricas.edificacion;
  const items = [
    [pisSam + " <small>/ " + pisRef + "</small>", "marcas de piscina de SAM 3 con solo la palabra, todas sobre piscinas reales, contra las que tiene Overture en las mismas seis teselas"],
    [fmt(r.cancha.texto.iou), "IoU en canchas: las que están en el mapa abierto las encuentra casi enteras"],
    [fmt(hil.ejemplo.iou) + " <small>vs " + fmt(hil.texto.iou) + "</small>", "IoU en las casas pegadas con una sola caja de ejemplo, contra solo la palabra <i>building</i>"],
    [fmt(META.segundos_por_pasada, 1) + " <small>s</small>", "por tesela y por palabra en una GPU de portátil (" + META.dispositivo.replace("NVIDIA GeForce ", "") + ")"],
  ];
  document.getElementById("cifras").innerHTML = items.map(([n, p]) => '<div class="cifra"><div class="n">' + n + "</div><p>" + p + "</p></div>").join("");
}

function tabla() {
  const filas = [];
  for (const [clase, modos] of Object.entries(META.resumen)) {
    for (const [modo, v] of Object.entries(modos)) {
      const etiqueta = modo === "texto" ? "«" + META.clases[clase].prompt + "»" : modo === "ejemplo" ? "«" + META.clases[clase].prompt + "» + 1 caja de ejemplo" : "«" + modo.split(":")[1] + "»";
      filas.push("<tr><td>" + NOMBRE[clase] + ", " + etiqueta + "</td><td>" + fmt(v.iou) + "</td><td>" + fmt(v.f1) + "</td><td>" + pct(v.exhaustividad_obj) + "</td><td>" + pct(v.precision_obj) + "</td><td>" + v.teselas + "</td></tr>");
    }
  }
  document.getElementById("tabla").innerHTML = "<thead><tr><th>Clase y prompt</th><th>IoU</th><th>F1</th><th>Objetos encontrados</th><th>Aciertos por objeto</th><th>Teselas</th></tr></thead><tbody>" + filas.join("") + "</tbody>";
}

function hallazgos() {
  const r = META.resumen;
  const hil = META.teselas.find((t) => t.id === "casas-en-hilera").metricas.edificacion;
  const pisSam = META.teselas.reduce((a, t) => a + ((t.sam3.texto || {}).piscina || 0), 0);
  const pisRef = META.teselas.reduce((a, t) => a + (t.referencia.piscina || 0), 0);
  const h = [
    ["Lo que el mapa no tiene, lo encuentra", "Con solo «swimming pool» hizo " + pisSam + " marcas en las seis teselas y, revisadas una por una, todas caen sobre piscinas: de un colegio, de conjuntos, en la terraza de un edificio. En un conjunto marcó la misma piscina doble, entera y por partes. Overture tiene " + pisRef + ". Es el uso más directo: completar una capa que nadie ha digitalizado."],
    ["Canchas: casi enteras", "Las canchas que sí están en Overture las encuentra con un IoU de " + fmt(r.cancha.texto.iou) + ", incluidas las de polvo de ladrillo y las sintéticas del colegio. Dar una caja de ejemplo no ayudó: con tan pocas canchas por tesela, quitar la de ejemplo deja casi nada que medir."],
    ["Casas pegadas: un ejemplo cambia todo", "En las manzanas de casas con techo de barro, «building» se queda con las de techo claro (IoU " + fmt(hil.texto.iou) + "). Con una caja sobre una sola casa sube a " + fmt(hil.ejemplo.iou) + ". Pero el mismo truco empeora otras teselas, y el promedio apenas se mueve (" + fmt(r.edificacion.texto.iou) + " a " + fmt(r.edificacion.ejemplo.iou) + "): no hay una palabra ni un ejemplo que sirva en todas partes. Ahí entra el ajuste con LoRA."],
  ];
  if (META.lora) {
    const L = META.lora;
    h.push(["Lo gratis antes que el LoRA", "SAM 3 trae además un mapa de «dónde hay lo que pediste» que casi nadie lee. En las casas pegadas da " + fmt(L.casas.sin_ajuste) + " sin entrenar, contra " + fmt(L.casas.instancias_building) + " de los objetos sueltos. Un LoRA de " + Math.round(L.minutos) + " minutos sobre el mismo sector lo sube en promedio de " + fmt(L.promedio.sin_ajuste) + " a " + fmt(L.promedio.lora) + ", sin empeorar ninguna tesela."]);
  }
  document.getElementById("hallazgos").innerHTML = h.map(([t, p]) => "<div><h3>" + t + "</h3><p>" + p + "</p></div>").join("");
}

// --- IoU en vivo: se rasteriza la tesela a 0,5 m en un lienzo y se cuentan píxeles ---
const LADO = 400;
function lienzoDe(features, esq) {
  const xs = esq.map((c) => c[0]), ys = esq.map((c) => c[1]);
  const w = Math.min(...xs), e = Math.max(...xs), s = Math.min(...ys), n = Math.max(...ys);
  const cv = document.createElement("canvas"); cv.width = cv.height = LADO;
  const g = cv.getContext("2d"); g.fillStyle = "#fff";
  for (const f of features) {
    const polis = f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.type === "MultiPolygon" ? f.geometry.coordinates : [];
    g.beginPath();
    for (const poli of polis) for (const anillo of poli) anillo.forEach(([x, y], i) => { const px = (x - w) / (e - w) * LADO, py = (n - y) / (n - s) * LADO; i ? g.lineTo(px, py) : g.moveTo(px, py); });
    g.fill("evenodd");
  }
  const d = g.getImageData(0, 0, LADO, LADO).data, m = new Uint8Array(LADO * LADO);
  for (let i = 0; i < m.length; i++) m[i] = d[i * 4 + 3] > 127 ? 1 : 0;
  return m;
}
function iou(a, b) { let i = 0, u = 0; for (let k = 0; k < a.length; k++) { const x = a[k], y = b[k]; if (x & y) i++; if (x | y) u++; } return u ? i / u : null; }
let curvas = {};
function calcularCurvas() {
  curvas = {};
  for (const [clase, modo] of [["edificacion", modoEdif], ["cancha", "texto"]]) {
    const ref = datosRef.features.filter((f) => f.properties.clase === clase);
    if (!ref.length) continue;
    const mr = lienzoDe(ref, actual.esquinas);
    const preds = datosSam.features.filter((f) => f.properties.clase === clase && f.properties.modo === modo);
    const pts = [];
    for (let u = 0; u <= 95; u += 5) { const p = preds.filter((f) => (f.properties.confianza ?? 1) >= u / 100); pts.push([u / 100, p.length ? iou(lienzoDe(p, actual.esquinas), mr) : 0, p.length]); }
    curvas[clase] = pts;
  }
  dibujarCurva();
}
function dibujarCurva() {
  const svg = document.getElementById("curva"); const X = (u) => 30 + u / 0.95 * 220, Y = (v) => 100 - v * 90;
  let h = '<line x1="30" y1="100" x2="250" y2="100" class="eje"/><line x1="30" y1="10" x2="30" y2="100" class="eje"/>' +
    '<text x="26" y="14" class="rot" text-anchor="end">1</text><text x="26" y="103" class="rot" text-anchor="end">0</text>' +
    '<text x="30" y="115" class="rot">0</text><text x="250" y="115" class="rot" text-anchor="end">0,95</text><text x="140" y="115" class="rot" text-anchor="middle">confianza mínima</text>';
  for (const [clase, pts] of Object.entries(curvas)) {
    h += '<polyline fill="none" stroke="' + COLOR[clase] + '" stroke-width="2.5" points="' + pts.map(([u, v]) => X(u) + "," + Y(v ?? 0)).join(" ") + '"/>';
    const p = pts.find((q) => Math.abs(q[0] - umbral) < 1e-6) || pts[0];
    h += '<circle cx="' + X(p[0]) + '" cy="' + Y(p[1] ?? 0) + '" r="4.5" fill="' + COLOR[clase] + '" stroke="#0d1f15" stroke-width="1.5"/>';
  }
  h += '<line x1="' + X(umbral) + '" y1="10" x2="' + X(umbral) + '" y2="100" class="marca"/>';
  svg.innerHTML = h;
  const partes = Object.entries(curvas).map(([c, pts]) => { const p = pts.find((q) => Math.abs(q[0] - umbral) < 1e-6) || pts[0]; return NOMBRE[c].toLowerCase() + " IoU " + fmt(p[1]) + " con " + p[2] + " máscaras"; });
  document.getElementById("curva-pie").textContent = partes.length ? partes.join(" · ") + " (calculado aquí, a 0,5 m)" : "Sin referencia para medir en esta tesela.";
}

function cuentas(t) {
  const filas = Object.keys(NOMBRE).map((c) => {
    const modo = c === "edificacion" ? modoEdif : "texto";
    const n = datosSam ? datosSam.features.filter((f) => f.properties.clase === c && f.properties.modo === modo && (f.properties.confianza ?? 1) >= umbral).length : (((t.sam3[modo] || {})[c]) || 0);
    return "<tr><td>" + NOMBRE[c] + "</td><td class='n'>" + n + "</td><td class='n'>" + (t.referencia[c] || 0) + "</td></tr>";
  });
  document.getElementById("cuentas").innerHTML = "<thead><tr><th></th><th>SAM 3</th><th>Overture</th></tr></thead><tbody>" + filas.join("") + "</tbody>";
}

async function elegir(id) {
  actual = META.teselas.find((t) => t.id === id);
  document.querySelectorAll("#teselas button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === id));
  document.getElementById("que").textContent = actual.que_hay[0].toUpperCase() + actual.que_hay.slice(1) + ".";
  cuentas(actual);
  const [sam, ref] = await Promise.all(["sam3", "referencia"].map((k) => fetch("datos/" + id + "_" + k + ".geojson").then((r) => r.json())));
  datosSam = sam; datosRef = ref; detenerRevelado(); calcularCurvas();
  const img = mapa.getSource("orto");
  if (img) img.updateImage({ url: "datos/" + id + ".jpg", coordinates: actual.esquinas });
  else mapa.addSource("orto", { type: "image", url: "datos/" + id + ".jpg", coordinates: actual.esquinas });
  for (const [k, d] of [["sam", sam], ["ref", ref]]) {
    if (mapa.getSource(k)) mapa.getSource(k).setData(d); else mapa.addSource(k, { type: "geojson", data: d });
  }
  if (!mapa.getLayer("orto")) {
    mapa.addLayer({ id: "orto", type: "raster", source: "orto", paint: { "raster-fade-duration": 0 } });
    mapa.addLayer({ id: "sam-relleno", type: "fill", source: "sam", paint: { "fill-color": ["match", ["get", "clase"], "edificacion", COLOR.edificacion, "piscina", COLOR.piscina, COLOR.cancha], "fill-opacity": 0.18 } });
    mapa.addLayer({ id: "sam-borde", type: "line", source: "sam", paint: { "line-color": ["match", ["get", "clase"], "edificacion", COLOR.edificacion, "piscina", COLOR.piscina, COLOR.cancha], "line-width": 2 } });
    mapa.addLayer({ id: "ref", type: "line", source: "ref", layout: { visibility: "none" }, paint: { "line-color": "#ffffff", "line-width": 1.5, "line-dasharray": [2, 1.5] } });
  }
  aplicar();
  const xs = actual.esquinas.map((c) => c[0]), ys = actual.esquinas.map((c) => c[1]);
  mapa.fitBounds([[Math.min(...xs), Math.min(...ys)], [Math.max(...xs), Math.max(...ys)]], { padding: 20, duration: 0 });
}

function aplicar() {
  if (!mapa.getLayer("sam-borde")) return;
  mapa.setFilter("sam-relleno", filtroSam());
  mapa.setFilter("sam-borde", filtroSam());
  mapa.setLayoutProperty("ref", "visibility", document.getElementById("ref").checked ? "visible" : "none");
  if (actual) cuentas(actual);
}

// --- revelar: las máscaras aparecen de la más segura a la menos segura ---
function detenerRevelado() { if (revelando) { cancelAnimationFrame(revelando); revelando = null; if (mapa.getSource("sam") && datosSam) mapa.getSource("sam").setData(datosSam); } }
function revelar() {
  detenerRevelado();
  const orden = [...datosSam.features].sort((a, b) => (b.properties.confianza ?? 1) - (a.properties.confianza ?? 1));
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { mapa.getSource("sam").setData(datosSam); return; }
  const t0 = performance.now(), dur = 2600;
  const paso = (t) => {
    const k = Math.min(1, (t - t0) / dur), n = Math.ceil(k * orden.length);
    mapa.getSource("sam").setData({ type: "FeatureCollection", features: orden.slice(0, n) });
    const c = orden[n - 1] ? fmt(orden[n - 1].properties.confianza ?? 1) : "—";
    document.getElementById("pedir").textContent = "confianza " + c + "…";
    if (k < 1) revelando = requestAnimationFrame(paso); else { revelando = null; document.getElementById("pedir").textContent = "Ver cómo responde, máscara por máscara"; }
  };
  revelando = requestAnimationFrame(paso);
}

mapa.on("click", "sam-borde", (e) => {
  const p = e.features[0].properties;
  new maplibregl.Popup({ closeButton: false }).setLngLat(e.lngLat).setHTML("<b>" + NOMBRE[p.clase] + "</b><br><span class='kicker'>confianza " + fmt(p.confianza) + "</span>").addTo(mapa);
});

(async () => {
  META = await fetch("datos/meta.json").then((r) => r.json());
  cifras(); tabla(); hallazgos();
  const caps = document.getElementById("capas");
  for (const c of Object.keys(NOMBRE)) {
    const l = document.createElement("label");
    l.className = "check capa";
    l.innerHTML = '<input type="checkbox" checked> <span class="muestra" style="border-color:' + COLOR[c] + '"></span> ' + NOMBRE[c] + ' <span class="kicker">«' + META.clases[c].prompt + "»</span>";
    l.querySelector("input").addEventListener("change", (e) => { visibles[c] = e.target.checked; aplicar(); });
    caps.appendChild(l);
  }
  const sel = document.getElementById("modo");
  const ed = META.clases.edificacion;
  sel.innerHTML = '<option value="texto">«' + ed.prompt + "»</option>" + ed.otros_prompts.map((p) => '<option value="texto:' + p + '">«' + p + "»</option>").join("") + '<option value="ejemplo">«' + ed.prompt + "» + 1 caja de ejemplo</option>";
  sel.addEventListener("change", () => { modoEdif = sel.value; aplicar(); calcularCurvas(); });
  const ru = document.getElementById("umbral");
  ru.addEventListener("input", () => { detenerRevelado(); umbral = ru.value / 100; document.getElementById("umbral-v").textContent = fmt(umbral); aplicar(); dibujarCurva(); });
  document.getElementById("pedir").addEventListener("click", revelar);
  document.getElementById("ref").addEventListener("change", aplicar);
  document.getElementById("teselas").innerHTML = META.teselas.map((t) => '<button type="button" data-id="' + t.id + '" aria-pressed="false" title="' + t.que_hay + '"><img src="datos/' + t.id + '.jpg" alt="' + t.id.replace(/-/g, " ") + '" loading="lazy"></button>').join("");
  document.querySelectorAll("#teselas button").forEach((b) => b.addEventListener("click", () => elegir(b.dataset.id)));
  const ir = () => elegir("colegio-y-estadio");
  if (mapa.loaded()) ir(); else mapa.on("load", ir);
})();
