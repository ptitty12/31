/* =========================
   UI logic for 31 Bot (FastAPI)
   - Fetches /api/hist with selected options
   - Renders tiles that show: kept cards, survival + delta, Q1/Median/Q3/Mean, and a histogram
   - Robust Plotly sizing via ResizeObserver + explicit width/height + image-load resize
   ========================= */

// --- constants
const JOKER_PNG = "Playing Cards/PNG-cards-1.3/black_joker.png";

// ---- helpers: map "K♥" => "Playing Cards/PNG-cards-1.3/king_of_hearts.png"; "10♦" => "Playing Cards/PNG-cards-1.3/10_of_diamonds.png"
function cardLabelToPng(label) {
  if (!label) return null;
  // safer parsing in case rank is "10"
  const suitMatch = label.match(/[♣♦♥♠]/);
  const suitChar = suitMatch ? suitMatch[0] : null;      // "♥"
  const rankTxt  = label.replace(/[♣♦♥♠]/g, "");         // "K" or "10"

  const suitMap = { "♣": "clubs", "♦": "diamonds", "♥": "hearts", "♠": "spades" };
  const rankMap = { "A": "ace", "K": "king", "Q": "queen", "J": "jack" };

  const suit = suitMap[suitChar];
  if (!suit) return null;

  const rank =
    rankMap[rankTxt] ? rankMap[rankTxt] :
    /^\d+$/.test(rankTxt) ? rankTxt : null;

  if (!rank) return null;

  // IMPORTANT: keep exact case and spaces to match files on disk; we will encode when assigning to <img>.src
  return `Playing Cards/PNG-cards-1.3/${rank}_of_${suit}.png`;
}

function makeImg(srcOrNull, alt) {
  const im = document.createElement("img");
  im.className = "cardimg";
  const src = srcOrNull ? srcOrNull : JOKER_PNG;
  im.src = encodeURI(src);           // encode space as %20
  im.alt = alt || "";
  im.decoding = "async";
  im.loading = "lazy";
  im.onerror = () => console.warn("Missing card image:", im.src);
  return im;
}

function fmtPct(x) { return x == null ? "—" : `${(x * 100).toFixed(1)}%`; }
function fmtDelta(x) {
  if (x == null) return "—";
  const sign = x >= 0 ? "+" : "−";
  const cls  = x >= 0 ? "up" : "down";
  return `<span class="${cls}">${sign}${(Math.abs(x) * 100).toFixed(1)}%</span>`;
}
function fmt1(x) { return x == null ? "—" : Number(x).toFixed(1); } // one decimal

function sortRouteKeys(routes) {
  const keys = Object.keys(routes);
  const ups = keys.filter(k => k.startsWith("up_drop:")).sort();
  const down = keys.includes("downcard") ? ["downcard"] : [];
  return [...ups, ...down];
}

// Compute the three kept cards (labels) for a route.
// - Up routes: keep (hand + up) minus the dropped label
// - Downcard & Knock: show wildcards (jokers)
function keptLabelsForRoute(routeKey, state) {
  if (routeKey === "downcard" || routeKey === "knock") {
    return ["Joker", "Joker", "Joker"];
  }
  if (!routeKey.startsWith("up_drop:")) return [];

  const drop = routeKey.split(":")[1]; // e.g., "K♥"
  const all = [...state.hand, state.up];
  const kept = [];
  let dropped = false;
  for (const lab of all) {
    if (!dropped && lab === drop) { dropped = true; continue; }
    kept.push(lab);
  }
  return kept.slice(0, 3);
}

// ---- robust Plotly bar chart that fits its container ----
function plotBarFit(div, xs, ys) {
  if (!div.style.position) div.style.position = "relative";
  const measure = () => {
    const r = div.getBoundingClientRect();
    return { w: Math.max(10, Math.floor(r.width)), h: Math.max(10, Math.floor(r.height)) };
  };
  const render = () => {
    const { w, h } = measure();
    const data = [{
      x: xs,
      y: ys,
      type: "bar",
      hovertemplate: "Score %{x}<br>Count %{y}<extra></extra>",
    }];
    const layout = {
      autosize: false,
      width: w,
      height: h,
      margin: { t: 8, r: 8, b: 32, l: 36 },
      xaxis: { title: "Score", fixedrange: true },
      yaxis: { title: "Count", fixedrange: true },
      showlegend: false,
    };
    const config = { displayModeBar: false, responsive: false };
    if (div._plotted) {
      Plotly.react(div, data, layout, config);
    } else {
      Plotly.newPlot(div, data, layout, config).then(() => (div._plotted = true));
    }
  };
  requestAnimationFrame(render);
  if (!div._ro) {
    div._ro = new ResizeObserver(() => {
      if (!div._plotted) return;
      const r = div.getBoundingClientRect();
      Plotly.relayout(div, { width: Math.max(10, Math.floor(r.width)), height: Math.max(10, Math.floor(r.height)) });
    });
    div._ro.observe(div);
  }
}

// ---- DOM refs
const form = document.getElementById("opts");
const grid = document.getElementById("grid");
const knockDiv = document.getElementById("knock");

// ---- submit handler
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  await runOnce();
});

// run once on load
runOnce();

async function runOnce() {
  const hand = document.getElementById("hand").value.trim();
  const up = document.getElementById("up").value.trim();
  const depth = document.getElementById("depth").value;
  const policy = document.getElementById("policy").value;
  const n_players = document.getElementById("n_players").value;
  const round_ix = document.getElementById("round_ix").value;
  const topkEl = document.getElementById("topk");
  const topk = topkEl ? (topkEl.value || "").trim() : "";

  // Loading skeleton with a progress area
  grid.innerHTML = `
    <div style="padding:12px;color:#6b7280">Loading…</div>
    <pre id="progress" style="margin:0;padding:12px;background:#fff;border:1px solid #e5e7eb;border-radius:8px;white-space:pre-wrap;overflow:auto;max-height:220px;"></pre>
  `;
  knockDiv.innerHTML = "";

  // Build URL
  let url =
    `/api/hist?hand=${encodeURIComponent(hand)}&up=${encodeURIComponent(up)}` +
    `&depth=${depth}&policy=${policy}&n_players=${n_players}&round_ix=${round_ix}`;
  if (policy === "topk" && topk) url += `&topk=${encodeURIComponent(topk)}`;

  const res = await fetch(url);
  const data = await res.json();

  // Optional server logs (only if backend returns them)
  const logsBox = document.getElementById("progress");
  if (logsBox && Array.isArray(data.logs)) logsBox.textContent = data.logs.join("\n");
  else if (logsBox) logsBox.textContent = "";

  // Map summaries by route
  const summaries = {};
  for (const s of data.summaries) summaries[s.route] = s;

  // Best delta highlight
  let bestKey = null, bestDelta = -Infinity;
  const routeKeys = sortRouteKeys(data.routes);
  for (const k of routeKeys) {
    const d = summaries[k]?.survival_change;
    if (d != null && d > bestDelta) { bestDelta = d; bestKey = k; }
  }

  // Build tiles
  grid.innerHTML = "";
  for (const key of routeKeys) {
    const summary = summaries[key];
    const dist = data.routes[key] || {};

    const tile = document.createElement("div");
    tile.className = "tile" + (key === bestKey ? " best" : "");

    // header with kept cards + title + survival
    const hdr = document.createElement("div");
    hdr.className = "hdr";

    // KEPT CARDS (3 images)
    const keptWrap = document.createElement("div");
    keptWrap.style.display = "flex";
    keptWrap.style.gap = "6px";

    const kept = keptLabelsForRoute(key, data.state);
    const keptPngs = kept.map(lab => (lab === "Joker") ? JOKER_PNG : cardLabelToPng(lab));

    for (const src of keptPngs) {
      const im = makeImg(src, "kept");
      im.style.width = "56px";
      im.style.height = "78px";
      keptWrap.appendChild(im);
    }

    const routeEl = document.createElement("div");
    routeEl.className = "route";
    routeEl.textContent =
      key === "downcard" ? "Downcard (blind draw)" :
      key.startsWith("up_drop:") ? `Upcard (drop ${key.split(":")[1]})` : key;

    const surv = document.createElement("div");
    surv.className = "surv";
    surv.innerHTML = `${fmtPct(summary?.survival)}&nbsp; ${fmtDelta(summary?.survival_change)}`;

    hdr.appendChild(keptWrap);
    hdr.appendChild(routeEl);
    hdr.appendChild(surv);
    tile.appendChild(hdr);

    // stats row (Q1 & Q3 with one decimal)
    const stats = document.createElement("div");
    stats.className = "stats";
    stats.innerHTML = `
      <div class="statbox"><div class="lbl">Q1</div><div class="val">${fmt1(summary?.p25)}</div></div>
      <div class="statbox"><div class="lbl">Median</div><div class="val">${summary?.p50 ?? "—"}</div></div>
      <div class="statbox"><div class="lbl">Q3</div><div class="val">${fmt1(summary?.p75)}</div></div>
      <div class="statbox"><div class="lbl">Mean</div><div class="val">${summary?.mean?.toFixed ? summary.mean.toFixed(1) : summary?.mean ?? "—"}</div></div>
    `;
    tile.appendChild(stats);

    // histogram
    const plotDiv = document.createElement("div");
    plotDiv.className = "plot";
    tile.appendChild(plotDiv);

    const xs = Object.keys(dist).map(k => parseInt(k, 10)).sort((a, b) => a - b);
    const ys = xs.map(x => dist[String(x)]);
    if (xs.length) {
      plotBarFit(plotDiv, xs, ys);
      // if kept images load after plot, resizing keeps it snug
      keptWrap.querySelectorAll("img").forEach(im => {
        im.addEventListener("load", () => {
          if (plotDiv && plotDiv._plotted) Plotly.Plots.resize(plotDiv);
        });
      });
    } else {
      plotDiv.textContent = "No data";
      plotDiv.style.display = "grid";
      plotDiv.style.placeItems = "center";
      plotDiv.style.color = "#6b7280";
      plotDiv.style.fontSize = "12px";
    }

    grid.appendChild(tile);
  }

  // Knock tile (kept are jokers; no histogram)
  const k = summaries["knock"];
  if (k) {
    const tile = document.createElement("div");
    tile.className = "tile knock-tile";

    const hdr = document.createElement("div");
    hdr.className = "hdr";

    const keptWrap = document.createElement("div");
    keptWrap.style.display = "flex";
    keptWrap.style.gap = "6px";
    for (let i = 0; i < 3; i++) {
      const im = makeImg(JOKER_PNG, "kept");
      im.style.width = "56px";
      im.style.height = "78px";
      keptWrap.appendChild(im);
    }

    const route = document.createElement("div");
    route.className = "route";
    route.textContent = "Knock (evaluate at round +1)";

    const surv = document.createElement("div");
    surv.className = "surv";
    surv.innerHTML = `${fmtPct(k?.survival)}&nbsp; ${fmtDelta(k?.survival_change)}`;

    hdr.appendChild(keptWrap);
    hdr.appendChild(route);
    hdr.appendChild(surv);
    tile.appendChild(hdr);

    const stats = document.createElement("div");
    stats.className = "stats";
    stats.innerHTML = `
      <div class="statbox"><div class="lbl">Q1</div><div class="val">${fmt1(k.p25)}</div></div>
      <div class="statbox"><div class="lbl">Median</div><div class="val">${k.p50}</div></div>
      <div class="statbox"><div class="lbl">Q3</div><div class="val">${fmt1(k.p75)}</div></div>
      <div class="statbox"><div class="lbl">Mean</div><div class="val">${(k.mean ?? 0).toFixed ? k.mean.toFixed(1) : k.mean}</div></div>
    `;
    tile.appendChild(stats);

    knockDiv.appendChild(tile);
  }
}
