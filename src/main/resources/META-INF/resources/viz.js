// The page's two live panels: the map of the corpus (where a question lands, and the path the graph search takes)
// and the GPU's telemetry. Plain canvas, no libraries.
(() => {
  const $ = id => document.getElementById(id);
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
  const AREA_LABEL = {language: 'language', 'core-libs': 'core libraries', hotspot: 'HotSpot VM', other: 'other (security, tools, client, …)'};

  // ------------------------------------------------------------------ the map
  const box = $('mapbox'), base = $('map'), fx = $('map-fx'), tip = $('tip');
  let M = null;                       // {n, xy, area, jep, jeps, areas, colors}
  let W = 0, H = 0, dpr = 1;
  let fit = {k: 1, cx: 0, cy: 0};     // data -> screen at zoom 1
  let view = {k: 1, x: 0, y: 0};      // user zoom/pan on top
  let Q = null;                       // the current question: {x, y, hops, sources, t0}
  const past = [];                    // earlier questions, faint
  let hot = null;                     // highlighted source number
  let hover = -1;

  const sx = x => ((x - fit.cx) * fit.k) * view.k + W / 2 + view.x;
  const sy = y => (-(y - fit.cy) * fit.k) * view.k + H / 2 + view.y;

  function resize() {
    dpr = window.devicePixelRatio || 1;
    W = box.clientWidth; H = box.clientHeight;
    for (const c of [base, fx]) { c.width = W * dpr; c.height = H * dpr; }
    if (M) computeFit();
    drawBase(); drawFx();
  }

  function computeFit() {
    // robust bounds: the 1st to 99th percentile on each axis, so a few outliers do not shrink the cloud
    const xs = [], ys = [];
    for (let i = 0; i < M.n; i++) { xs.push(M.xy[2 * i]); ys.push(M.xy[2 * i + 1]); }
    xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
    const q = (a, p) => a[Math.floor(p * (a.length - 1))];
    const x0 = q(xs, .01), x1 = q(xs, .99), y0 = q(ys, .01), y1 = q(ys, .99);
    fit = {k: Math.min((W - 40) / (x1 - x0), (H - 40) / (y1 - y0)), cx: (x0 + x1) / 2, cy: (y0 + y1) / 2};
  }

  function drawBase() {
    const g = base.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    if (!M) return;
    const r = Math.min(3.2, 1.3 * Math.sqrt(view.k));
    const dim = Q ? 0.32 : 0.6;
    // "other" first, so the three coloured areas sit on top of it
    for (const a of [3, 0, 1, 2]) {
      g.fillStyle = M.colors[a]; g.globalAlpha = a === 3 ? dim * 0.8 : dim;
      g.beginPath();
      for (let i = 0; i < M.n; i++) {
        if (M.area[i] !== a) continue;
        const x = sx(M.xy[2 * i]), y = sy(M.xy[2 * i + 1]);
        if (x < -4 || y < -4 || x > W + 4 || y > H + 4) continue;
        g.moveTo(x + r, y); g.arc(x, y, r, 0, 6.2832);
      }
      g.fill();
    }
    g.globalAlpha = 1;
  }

  function diamond(g, x, y, s) { g.beginPath(); g.moveTo(x, y - s); g.lineTo(x + s, y); g.lineTo(x, y + s); g.lineTo(x - s, y); g.closePath(); }

  function drawFx(now) {
    const g = fx.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    if (!M) return;
    const ink = css('--mark');
    // earlier questions: faint diamonds
    g.fillStyle = ink; g.globalAlpha = 0.25;
    for (const p of past) { diamond(g, sx(p.x), sy(p.y), 4); g.fill(); }
    g.globalAlpha = 1;
    if (Q) {
      const t = (now ?? performance.now()) - Q.t0;
      const hopMs = Math.max(8, Math.min(45, 1100 / Math.max(1, Q.hops.length)));
      const shown = Math.max(0, Math.min(Q.hops.length, Math.floor((t - 250) / hopMs)));
      // the search's path: upper layers dashed, layer 0 solid; the newest hop brightest
      g.lineCap = 'round';
      for (let h = 0; h < shown; h++) {
        const [a, b, level] = Q.hops[h];
        const fresh = h > shown - 6 && shown < Q.hops.length;
        g.strokeStyle = ink; g.globalAlpha = fresh ? 0.95 : (level > 0 ? 0.7 : 0.42);
        g.lineWidth = level > 0 ? 1.6 : 1;
        g.setLineDash(level > 0 ? [4, 3] : []);
        g.beginPath(); g.moveTo(sx(M.xy[2 * a]), sy(M.xy[2 * a + 1])); g.lineTo(sx(M.xy[2 * b]), sy(M.xy[2 * b + 1])); g.stroke();
        g.setLineDash([]);
        g.globalAlpha = fresh ? 1 : 0.55; g.fillStyle = ink;
        g.beginPath(); g.arc(sx(M.xy[2 * b]), sy(M.xy[2 * b + 1]), fresh ? 2.6 : 1.6, 0, 6.2832); g.fill();
      }
      g.globalAlpha = 1;
      const qx = sx(Q.x), qy = sy(Q.y);
      const done = shown >= Q.hops.length;
      // the question: a diamond that drops in, then pulses once
      const k = Math.min(1, t / 250);
      const pulse = done ? 0 : 6 * Math.abs(Math.sin(t / 180));
      g.fillStyle = ink; g.strokeStyle = '#0b0f14'; g.lineWidth = 2;
      diamond(g, qx, qy - (1 - k) * 30, 7 + pulse * 0.3); g.fill(); g.stroke();
      if (done) {
        g.font = '600 12px system-ui, sans-serif'; g.textAlign = 'left'; g.textBaseline = 'middle';
        const tw = g.measureText('your question').width, lx = qx - tw / 2 - 8, ly = qy + 24;
        g.fillStyle = '#0b0f14d9'; g.beginPath(); g.roundRect(lx, ly - 10, tw + 16, 20, 6); g.fill();
        g.fillStyle = ink; g.fillText('your question', lx + 8, ly);
        if (!Q.zoomed) { Q.zoomed = true; zoomTo(Q); }
      }
      // the sources: spokes from the question, numbered rings
      if (done) {
        const a = Math.min(1, (t - 250 - Q.hops.length * hopMs) / 300);
        g.globalAlpha = 0.35 * a; g.strokeStyle = ink; g.lineWidth = 1;
        for (const s of Q.sources) { g.beginPath(); g.moveTo(qx, qy); g.lineTo(sx(M.xy[2 * s.ordinal]), sy(M.xy[2 * s.ordinal + 1])); g.stroke(); }
        g.globalAlpha = a;
        g.font = '700 11px system-ui, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
        // markers that would cover each other are pushed apart, with a leader line back to their dot
        const pos = Q.sources.map(s => ({s, x0: sx(M.xy[2 * s.ordinal]), y0: sy(M.xy[2 * s.ordinal + 1])}));
        pos.forEach(p => { p.x = p.x0; p.y = p.y0; });
        for (let it = 0; it < 30; it++) {
          for (let i = 0; i < pos.length; i++) for (let j = i + 1; j < pos.length; j++) {
            const a = pos[i], b = pos[j]; let dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy);
            if (d >= 22) continue;
            if (d < 0.01) { dx = Math.cos(i + j); dy = Math.sin(i + j); d = 1; }
            const push = (22 - d) / 2;
            a.x -= dx / d * push; a.y -= dy / d * push; b.x += dx / d * push; b.y += dy / d * push;
          }
        }
        g.strokeStyle = ink; g.lineWidth = 1;
        for (const p of pos) if (Math.hypot(p.x - p.x0, p.y - p.y0) > 2) {
          g.beginPath(); g.moveTo(p.x0, p.y0); g.lineTo(p.x, p.y); g.stroke();
          g.fillStyle = ink; g.beginPath(); g.arc(p.x0, p.y0, 2.2, 0, 6.2832); g.fill();
        }
        for (const {s, x, y} of pos) {
          const big = String(s.n) === hot;
          g.fillStyle = '#0b0f14'; g.beginPath(); g.arc(x, y, big ? 12 : 9, 0, 6.2832); g.fill();
          g.strokeStyle = big ? css('--java') : ink; g.lineWidth = big ? 3 : 2; g.stroke();
          g.fillStyle = ink; g.fillText(s.n, x, y + 0.5);
        }
        g.globalAlpha = 1;
      }
      if (!done || t < 250 + Q.hops.length * hopMs + 400) requestAnimationFrame(drawFx);
    }
    if (hover >= 0) {
      g.strokeStyle = css('--java'); g.lineWidth = 2;
      g.beginPath(); g.arc(sx(M.xy[2 * hover]), sy(M.xy[2 * hover + 1]), 6, 0, 6.2832); g.stroke();
    }
  }

  // after the trace: glide in on the question's neighbourhood (the layer-0 path and the sources)
  let tween = null;
  function zoomTo(q) {
    const xs = [q.x], ys = [q.y];
    for (const s of q.sources) { xs.push(M.xy[2 * s.ordinal]); ys.push(M.xy[2 * s.ordinal + 1]); }
    for (const [a, b, level] of q.hops) if (level === 0) for (const o of [a, b]) { xs.push(M.xy[2 * o]); ys.push(M.xy[2 * o + 1]); }
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const k = Math.max(1, Math.min(5, (W * 0.6) / ((x1 - x0) * fit.k + 1e-6), (H * 0.6) / ((y1 - y0) * fit.k + 1e-6)));
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const to = {k, x: -(cx - fit.cx) * fit.k * k, y: (cy - fit.cy) * fit.k * k};
    const from = {...view}, t0 = performance.now();
    tween = () => {
      const u = Math.min(1, (performance.now() - t0) / 900), e = u < .5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2;
      view = {k: from.k + (to.k - from.k) * e, x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e};
      drawBase(); drawFx();
      if (u < 1 && tween) requestAnimationFrame(tween); else tween = null;
    };
    requestAnimationFrame(tween);
  }

  function nearest(px, py, maxPx) {
    let best = -1, bd = maxPx * maxPx;
    for (let i = 0; i < M.n; i++) {
      const dx = sx(M.xy[2 * i]) - px, dy = sy(M.xy[2 * i + 1]) - py, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }

  let drag = null;
  box.addEventListener('pointerdown', e => { tween = null; drag = {x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false}; box.setPointerCapture(e.pointerId); });
  box.addEventListener('pointermove', e => {
    const r = box.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; box.classList.add('drag'); }
      if (drag.moved) { view.x = drag.vx + dx; view.y = drag.vy + dy; drawBase(); drawFx(); }
      return;
    }
    if (!M) return;
    const i = nearest(px, py, 10);
    if (i !== hover) { hover = i; drawFx(); }
    if (i < 0) { tip.style.display = 'none'; return; }
    const j = M.jeps[M.jep[i]], src = Q && Q.sources.find(s => s.ordinal === i);
    tip.innerHTML = `<b>${esc(j.title)}</b>${esc(AREA_LABEL[M.areas[M.area[i]]])}${src ? ` · <b style="display:inline">source ${src.n}</b>` : ''}`;
    tip.style.display = 'block';
    tip.style.left = Math.min(px + 14, W - tip.offsetWidth - 6) + 'px';
    tip.style.top = Math.min(py + 14, H - tip.offsetHeight - 6) + 'px';
  });
  box.addEventListener('pointerup', e => {
    const wasDrag = drag && drag.moved; drag = null; box.classList.remove('drag');
    if (!wasDrag && hover >= 0) window.open(M.jeps[M.jep[hover]].url, '_blank', 'noopener');
  });
  box.addEventListener('pointerleave', () => { hover = -1; tip.style.display = 'none'; drawFx(); });
  box.addEventListener('wheel', e => {
    e.preventDefault(); tween = null;
    const r = box.getBoundingClientRect(), px = e.clientX - r.left - W / 2, py = e.clientY - r.top - H / 2;
    const f = Math.exp(-e.deltaY * 0.0015), k = Math.max(0.5, Math.min(40, view.k * f)), g = k / view.k;
    view.x = px - (px - view.x) * g; view.y = py - (py - view.y) * g; view.k = k;
    drawBase(); drawFx();
  }, {passive: false});
  box.addEventListener('dblclick', () => { tween = null; view = {k: 1, x: 0, y: 0}; drawBase(); drawFx(); });
  new ResizeObserver(resize).observe(box);

  async function loadMap() {
    try {
      const m = await (await fetch('/api/map')).json();
      M = {n: m.n, xy: new Float32Array(b64(m.xy)), area: new Uint8Array(b64(m.area)), jep: new Uint16Array(b64(m.jep)),
           jeps: m.jeps, areas: m.areas, colors: ['--a1', '--a2', '--a3', '--a4'].map(css)};
      const counts = m.areas.map(() => 0); for (const a of M.area) counts[a]++;
      $('legend').innerHTML = m.areas.map((a, i) => `<span><i style="background:${M.colors[i]}"></i>${esc(AREA_LABEL[a] || a)} <span style="opacity:.7">${counts[i].toLocaleString()}</span></span>`).join('')
        + '<span><i class="q"></i>question</span><span><i class="h"></i>graph search path</span><span><i class="s"></i>sources</span>';
      const p = m.projection;
      $('map-sub').textContent = `${m.n.toLocaleString()} paragraphs of ${m.jeps.length} JEPs · 1024 dimensions → 2 (PCA on the ${p.where}, ${p.millis} ms)`;
      computeFit(); drawBase(); drawFx();
    } catch (e) { $('map-sub').textContent = 'the map is not available'; }
  }

  function showQuestion(map, sources) {
    if (!M || !map) return;
    if (Q) past.push({x: Q.x, y: Q.y});
    if (past.length > 12) past.shift();
    Q = {x: map.query[0], y: map.query[1], hops: map.hops, sources, t0: performance.now()};
    view = {k: 1, x: 0, y: 0}; tween = null;
    hot = null;
    const up = map.hops.filter(h => h[2] > 0).length;
    $('mapnote').innerHTML = `search visited <b>${map.visited.toLocaleString()}</b> of ${M.n.toLocaleString()} paragraphs<br>`
      + `${up} hop${up === 1 ? '' : 's'} on the upper layers, ${map.hops.length - up} on layer 0`;
    drawBase(); requestAnimationFrame(drawFx);
  }

  function highlight(n) { hot = n; drawFx(); }

  // ------------------------------------------------------------------ the GPU
  const SPARKS = [
    {key: 'util', label: 'GPU busy', unit: '%', max: () => 100, fmt: v => v.toFixed(0) + '%'},
    {key: 'powerW', label: 'power', unit: 'W', max: s => s.powerLimitW || 450, fmt: v => v.toFixed(0) + ' W'},
    {key: 'mem', label: 'memory', unit: 'GB', max: s => s.memTotalMiB / 1024, fmt: v => v.toFixed(1) + ' GB'},
    {key: 'tokensPerSecond', label: 'answer speed', unit: 'tok/s', max: (s, all) => Math.max(60, ...all.map(x => x.tokensPerSecond)), fmt: v => v.toFixed(0) + ' tok/s'},
  ];
  const samples = [];
  const KEEP = 240;
  let cross = -1;   // index of the sample under the crosshair
  $('sparks').innerHTML = SPARKS.map(s => `<div class="spark"><div class="lab">${s.label}<b id="v-${s.key}">–</b></div><canvas id="c-${s.key}"></canvas></div>`).join('');
  const val = (s, key) => key === 'mem' ? s.memUsedMiB / 1024 : s[key];
  const PHASE = {embed: '--ph-embed', search: '--ph-embed', prefill: '--ph-prefill', decode: '--ph-decode'};
  const PHASE_LABEL = {idle: 'idle', embed: 'step 1: embedding the question', search: 'step 2: searching', prefill: 'step 3: reading the sources', decode: 'step 4: writing the answer'};

  function drawSparks() {
    if (!samples.length) return;
    const last = samples[samples.length - 1];
    for (const sp of SPARKS) {
      const c = $('c-' + sp.key), w = c.clientWidth, h = c.clientHeight;
      if (c.width !== w * dpr) { c.width = w * dpr; c.height = h * dpr; }
      const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
      const max = sp.max(last, samples) || 1, n = KEEP, step = w / (n - 1), off = n - samples.length;
      const X = i => (i + off) * step, Y = v => h - 3 - (h - 8) * Math.min(1, v / max);
      // phase bands behind the line
      for (let i = 0; i < samples.length; i++) {
        const p = PHASE[samples[i].phase]; if (!p) continue;
        g.fillStyle = css(p); g.fillRect(X(i) - step / 2, 0, step + 0.5, h);
      }
      g.strokeStyle = css('--line'); g.lineWidth = 1; g.beginPath(); g.moveTo(0, h - 2.5); g.lineTo(w, h - 2.5); g.stroke();
      g.strokeStyle = css('--a1'); g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath();
      samples.forEach((s, i) => { const x = X(i), y = Y(val(s, sp.key)); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.stroke();
      const ci = cross >= 0 ? cross : samples.length - 1;
      g.fillStyle = css('--a1'); g.beginPath(); g.arc(X(ci), Y(val(samples[ci], sp.key)), 3.5, 0, 6.2832); g.fill();
      if (cross >= 0) { g.strokeStyle = css('--dim'); g.lineWidth = 1; g.beginPath(); g.moveTo(X(ci), 0); g.lineTo(X(ci), h); g.stroke(); }
      g.fillStyle = css('--dim'); g.font = '10px system-ui, sans-serif'; g.textAlign = 'right'; g.textBaseline = 'top';
      g.fillText(sp.fmt(max), w - 2, 1);
      $('v-' + sp.key).textContent = sp.fmt(val(samples[ci], sp.key));
    }
    const s = cross >= 0 ? samples[cross] : last;
    $('g-phase').textContent = cross >= 0 ? `${((last.t - s.t) / 1000).toFixed(1)} s ago: ${PHASE_LABEL[s.phase] || s.phase}` : PHASE_LABEL[s.phase] || s.phase;
    $('g-temp').textContent = s.tempC + ' °C';
    $('g-clock').textContent = (s.smMHz / 1000).toFixed(2) + ' GHz';
  }

  for (const sp of SPARKS) {
    const c = $('c-' + sp.key);
    c.addEventListener('pointermove', e => {
      const r = c.getBoundingClientRect(), i = Math.round((e.clientX - r.left) / (r.width / (KEEP - 1))) - (KEEP - samples.length);
      cross = i >= 0 && i < samples.length ? i : -1; drawSparks();
    });
    c.addEventListener('pointerleave', () => { cross = -1; drawSparks(); });
  }

  function telemetry() {
    const es = new EventSource('/api/telemetry');
    es.onmessage = m => {
      const s = JSON.parse(m.data);
      samples.push(s); if (samples.length > KEEP) { samples.shift(); if (cross > 0) cross--; }
      drawSparks();
    };
    es.onerror = () => { es.close(); setTimeout(telemetry, 3000); };
  }

  const history = [];
  function addHistory(q, stats, embedMillis, searchMicros) {
    history.unshift({q, embed: embedMillis, search: searchMicros / 1000, ttft: stats.ttftMillis, tps: stats.tokensPerSecond, tokens: stats.tokens});
    history.length = Math.min(history.length, 5);
    $('hist').innerHTML = '<tr><th>recent questions</th><th>embed</th><th>search</th><th>first token</th><th>tok/s</th></tr>'
      + history.map(h => `<tr><td title="${esc(h.q)}">${esc(h.q)}</td><td>${h.embed} ms</td><td>${h.search.toFixed(1)} ms</td><td>${(h.ttft / 1000).toFixed(1)} s</td><td>${h.tps.toFixed(0)}</td></tr>`).join('');
  }

  window.AskViz = {showQuestion, highlight, addHistory, setGpuName: n => { $('g-name').textContent = String(n).replace(/^NVIDIA (GeForce )?/, ''); $('g-name').title = n; }};
  resize(); loadMap(); telemetry();
})();
