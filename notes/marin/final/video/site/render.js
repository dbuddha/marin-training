(() => {
const D = window.DATA;
const C = { navy: '#385c8f', navy2: '#8696b1', navy3: '#c3c9d4', teal: '#3a8a86', tealt: '#2d6e6a', terra: '#a55f5d', terra2: '#d4aaa3',
  ochre: '#a8772f', ochre2: '#d9bf8f', ink: '#1f1e1b', ink2: '#3f3b35', muted: '#6b635a', rule: '#c4b6a6', grey: '#9e9284', field: '#f1e8df', ochre3: '#ead9b8' };
const NS = 'http://www.w3.org/2000/svg';
function el(tag, a, p, txt) {
  const e = document.createElementNS(NS, tag);
  for (const k in a) e.setAttribute(k, a[k]);
  if (txt !== undefined) e.innerHTML = txt;
  if (p) p.appendChild(e);
  return e;
}
const T = (p, x, y, s, cls, attrs) => el('text', Object.assign({ x, y, class: cls || 's17' }, attrs || {}), p, s);
const g = (p, step, extra) => el('g', Object.assign(step ? { 'data-step': String(step) } : {}, extra || {}), p);
const f3 = v => v.toFixed(3), sign = v => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(2);
const pow = (m, e) => `${m}×10<tspan dy="-9" font-size="12">${e}</tspan>`;

/* slide 2: testbed lanes */
(function lanes() {
  const host = document.getElementById('lanes');
  const L = [
    { step: 1, name: 'DataDecide', a: '24 recipes · 3 seeds', b: '10 OLMES tasks · 37,682 questions' },
    { step: 1, name: 'Marin swarms', a: '238 mixtures, 1 run each', b: '+ 10 seed repeats per setting' },
    { step: 2, name: 'Delphi (Marin)', a: '11 budgets × 3 seeds', b: 'seeds 0, 42, 62746 · 33 checkpoints' },
    { step: 3, name: 'My training runs', a: '202 PyTorch Llama runs', b: '162 at 512 wide · 40 at 768 wide' },
  ];
  L.forEach((l, i) => {
    const fr = document.createElement('div');
    fr.className = 'frame'; fr.dataset.step = l.step;
    fr.style.cssText = `left:80px;top:${196 + i * 206}px;width:1270px;height:190px;padding:10px`;
    fr.innerHTML = `<div class="field" style="height:170px"><svg viewBox="0 0 1250 170" width="1250" height="170"></svg></div>`;
    host.appendChild(fr);
    const s = fr.querySelector('svg');
    T(s, 26, 58, l.name, 's22 b'); T(s, 26, 94, l.a, 's18 i2'); T(s, 26, 124, l.b, 's16 m');
    el('line', { x1: 330, y1: 20, x2: 330, y2: 150, stroke: C.rule }, s);
    const node = (x, y, w, h, t1, t2, truth) => {
      el('rect', { x, y, width: w, height: h, rx: 10, fill: truth ? C.navy : C.field, stroke: truth ? C.navy : C.navy2, 'stroke-width': 2 }, s);
      T(s, x + w / 2, y + (t2 ? 28 : 36), t1, 's18 b mid', truth ? { style: 'fill:#f1e8df' } : {});
      if (t2) T(s, x + w / 2, y + 52, t2, 's16 mid', truth ? { style: 'fill:#f1e8df' } : { class: 's16 mid m' });
    };
    const head = (x, y) => el('path', { d: `M${x - 16},${y - 9} L${x},${y} L${x - 16},${y + 9} Z`, fill: C.navy }, s);
    const arrow = (x1, x2, y, lab) => { el('path', { d: `M${x1},${y} L${x2 - 14},${y}`, stroke: C.navy, 'stroke-width': 3, fill: 'none' }, s); head(x2, y); if (lab) T(s, (x1 + x2) / 2, y - 12, lab, 's15 mid m'); };
    const seeds = (x, y, n) => { for (let k = 0; k < n; k++) el('circle', { cx: x + k * 16, cy: y, r: 5.5, fill: C.ochre }, s); };
    const seedrow = (x) => { seeds(x, 116, 1); T(s, x + 12, 122, 'each mixture', 's15 m'); seeds(x + 116, 116, 10); T(s, x + 116, 146, 'one mixture, 10 seeds', 's15 m'); };
    if (i === 0) {
      const small = (y, t) => { el('rect', { x: 370, y, width: 210, height: 40, rx: 10, fill: C.field, stroke: C.navy2, 'stroke-width': 2 }, s); T(s, 388, y + 27, t, 's18'); seeds(538, y + 20, 3); };
      small(20, '<tspan class="b">150M</tspan> decide'); small(84, '<tspan class="b">300M</tspan> decide');
      el('path', { d: 'M580,40 C640,40 640,64 700,64 M580,104 C640,104 640,64 700,64 L856,64', stroke: C.navy, 'stroke-width': 3, fill: 'none' }, s); head(870, 64);
      T(s, 785, 52, 'predicts', 's15 mid m');
      node(870, 30, 340, 68, '1B · truth', '3-seed mean, 10-task accuracy', true); seeds(1016, 118, 3);
      T(s, 370, 152, 'ochre dot = one training seed', 's15 ochre');
    } else if (i === 1) {
      node(370, 24, 270, 72, 'Llama 160M · 1.2B tok', 'decide'); seedrow(400, 1, 10);
      arrow(640, 770, 60, 'predicts');
      node(770, 24, 270, 72, 'Llama 200M · 6B tok', 'truth · 5× tokens, half peak LR', true); seedrow(800, 1, 10);
      node(1060, 24, 170, 72, 'Qwen3 360M', '1.6B tok · same size');
      T(s, 1145, 124, 'repeats vary', 's15 mid ochre'); T(s, 1145, 144, 'data seed only', 's15 mid ochre');
    } else if (i === 2) {
      const B = [['3e18', 3e18], ['9e18', 9e18], ['2e19', 2e19], ['3e19', 3e19], ['5e19', 5e19], ['9e19', 9e19], ['2e20', 2e20], ['3e20', 3e20], ['6e20', 6e20], ['1e21', 1e21], ['1e22', 1e22]];
      const lx = v => 380 + (Math.log10(v) - Math.log10(3e18)) / (22 - Math.log10(3e18)) * 820;
      el('line', { x1: 370, y1: 116, x2: 1210, y2: 116, stroke: C.ink2, 'stroke-width': 1.5 }, s);
      B.forEach(([k, v]) => {
        const x = lx(v), mixed = D.delphi_mixed[k];
        el('circle', { cx: x, cy: 46, r: 8, fill: mixed ? 'none' : C.ochre, stroke: mixed ? C.terra : C.ochre, 'stroke-width': 2.5 }, s);
        el('circle', { cx: x, cy: 68, r: 8, fill: C.ochre }, s);
        el('circle', { cx: x, cy: 90, r: 8, fill: C.ochre }, s);
        el('line', { x1: x, y1: 111, x2: x, y2: 121, stroke: C.ink2 }, s);
      });
      [[3e18, pow(3, 18), 'mid'], [1e20, pow(1, 20), 'mid'], [1e21, pow(1, 21) + ' · 3.4B params', 'mid'], [1e22, pow(1, 22) + ' · 9.7B', 'end']].forEach(([v, t, a]) => T(s, a === 'end' ? lx(v) + 10 : lx(v), 144, t, 's16 i2 ' + a));
      T(s, 380, 164, 'training FLOPs, log scale', 's15 m');
      el('circle', { cx: 378, cy: 18, r: 7, fill: 'none', stroke: C.terra, 'stroke-width': 2.5 }, s);
      T(s, 392, 24, 'seed 0 from older code at 8 of 11 budgets; main tests pair seeds 42 and 62746', 's16 terra');
    } else {
      const gx = 370, gy = 30;
      for (let a = 0; a < 6; a++) for (let b = 0; b < 6; b++) el('rect', { x: gx + b * 13, y: gy + a * 13, width: 11, height: 11, rx: 2, fill: (a + b) % 2 ? C.navy2 : C.navy3 }, s);
      T(s, 470, 52, '72 · 6×6 init × data grid (36) + no-op (24) + kernel (12)', 's18 b'); T(s, 470, 78, '512 wide · 400M tokens · grid and no-op on deterministic kernels', 's16 m');
      el('rect', { x: 370, y: 112, width: 34, height: 14, rx: 3, fill: C.navy2 }, s); el('rect', { x: 412, y: 112, width: 34, height: 14, rx: 3, fill: C.ochre2 }, s);
      T(s, 470, 126, '90 · A/B arms against a 50/50 mixture base, shared seeds', 's18 b');
      T(s, 1000, 52, '40 · 768 wide, 1.2B tokens', 's18 b'); T(s, 1000, 78, 'A/B and no-op at larger size', 's16 m');
    }
  });
})();

/* slide 3: Q1 dot rows */
(function q1() {
  const s = document.getElementById('q1');
  const x = v => 430 + (v - 0.45) / 0.55 * 680, y0 = 108, dy = 106, axY = 640;
  const base = g(s), avg = g(s, 1), one = g(s, 2);
  el('line', { x1: x(0.5), y1: 52, x2: x(0.5), y2: axY, stroke: C.grey, 'stroke-dasharray': '5 6', 'stroke-width': 1.5 }, base);
  T(base, x(0.5), 42, 'chance 0.5', 's16 mid m');
  el('line', { x1: x(0.45), y1: axY, x2: x(1), y2: axY, stroke: C.ink2, 'stroke-width': 1.5 }, base);
  [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => { el('line', { x1: x(v), y1: axY, x2: x(v), y2: axY + 8, stroke: C.ink2 }, base); T(base, x(v), axY + 30, v.toFixed(1), 's16 mid i2'); });
  T(base, x(0.725), axY + 60, 'decision accuracy · higher is better', 's16 mid m');
  D.q1.forEach((r, i) => {
    const y = y0 + i * dy;
    T(base, 24, y - 4, r.name, 's20 b'); T(base, 24, y + 22, r.sub, 's16 m');
    el('line', { x1: x(0.45), y1: y + 34, x2: x(1), y2: y + 34, stroke: C.rule, 'stroke-width': .8 }, base);
    if (r.ceil) { el('line', { x1: x(r.ceil), y1: y - 16, x2: x(r.ceil), y2: y + 16, stroke: C.grey, 'stroke-width': 3 }, base); T(base, x(r.ceil), y + 30, 'ceiling', 's15 mid m'); }
    el('circle', { cx: x(r.avg), cy: y, r: 12, fill: C.navy }, avg);
    T(avg, x(r.avg), y - 20, f3(r.avg), 's22 k mid navy halo');
    el('line', { x1: x(r.one) + 12, y1: y, x2: x(r.avg) - 12, y2: y, stroke: C.terra2, 'stroke-width': 4 }, one);
    el('circle', { cx: x(r.one), cy: y, r: 12, fill: C.terra }, one);
    T(one, x(r.one), y - 20, f3(r.one), 's22 k mid terra halo');
    const d = r.one - r.avg;
    T(one, (x(r.one) + x(r.avg)) / 2, y + 30, sign(d) + (r.ci ? ` [${sign(r.ci[0])}, ${sign(r.ci[1])}]` : ''), 's16 mid terra halo');
  });
  const lg = g(s);
  el('circle', { cx: 440, cy: 718, r: 9, fill: C.navy }, lg); T(lg, 456, 724, 'average of all evals', 's16');
  el('circle', { cx: 650, cy: 718, r: 9, fill: C.terra }, lg); T(lg, 666, 724, 'single highest-SNR eval', 's16');
  el('line', { x1: 880, y1: 708, x2: 880, y2: 728, stroke: C.grey, 'stroke-width': 3 }, lg); T(lg, 892, 724, 'noise ceiling', 's16');
})();

/* slide 4: Q2 mechanism */
(function q2m() {
  const s = document.getElementById('q2m');
  const v = [30, 110, 60, 150, 20, 90, 130, 50, 170, 80, 40, 140, 100, 70], e = [4, -6, 7, -3, 5, -8, 2, 6, -5, 3, -7, 5, -2, 6];
  const x = j => 110 + j * 42, U = 54;
  const a = g(s, 1);
  el('line', { x1: 80, y1: 60, x2: 80, y2: 360, stroke: C.ink2 }, a); el('line', { x1: 80, y1: 360, x2: 700, y2: 360, stroke: C.ink2 }, a);
  T(a, 70, 52, 'score', 's16 end m'); T(a, 700, 388, 'questions in one task →', 's16 end m');
  v.forEach((d, j) => {
    el('line', { x1: x(j), y1: 90 + d, x2: x(j), y2: 90 + d + U + e[j], stroke: C.rule, 'stroke-width': 1.5 }, a);
    el('circle', { cx: x(j), cy: 90 + d, r: 8, fill: C.navy }, a);
    el('circle', { cx: x(j), cy: 90 + d + U + e[j], r: 8, fill: C.ochre }, a);
  });
  el('circle', { cx: 100, cy: 30, r: 8, fill: C.navy }, a); T(a, 114, 36, 'seed A', 's17');
  el('circle', { cx: 200, cy: 30, r: 8, fill: C.ochre }, a); T(a, 214, 36, 'seed B (same recipe)', 's17'); T(a, 700, 36, 'schematic', 's15 end m');
  el('path', { d: 'M716,120 L730,120 L730,174 L716,174', fill: 'none', stroke: C.ochre, 'stroke-width': 3 }, a);
  T(a, 740, 140, 'u: one shift', 's17 b ochre'); T(a, 740, 162, 'for every', 's17 ochre'); T(a, 740, 184, 'question', 's17 ochre');
  T(a, 80, 424, 'u carries 89–100% of within-task seed variance on DataDecide', 's17 i2');
  T(a, 80, 448, 'log-prob at 300M (exploratory), and a median 96.5–97.2% on the swarms', 's17 i2');
  const b = g(s, 2);
  const chip = (cx, cy, t, fill, fg) => { el('rect', { x: cx - 36, y: cy - 22, width: 72, height: 40, rx: 8, fill }, b); T(b, cx, cy + 6, t, 's20 k mid', { style: `fill:${fg}` }); };
  T(b, 80, 516, 'seed-to-seed difference contains', 's18'); chip(450, 510, 'u', C.ochre, '#f1e8df'); chip(530, 510, 'e/N', C.navy3, C.ink);
  T(b, 80, 576, 'unpaired item SE estimates', 's18'); chip(450, 570, 'v/N', '#d8cdc1', C.ink); chip(530, 570, 'e/N', C.navy3, C.ink);
  T(b, 80, 636, 'paired item SE estimates', 's18'); chip(530, 630, 'e/N', C.navy3, C.ink);
  T(b, 616, 516, '← what a tie rule needs', 's16 m');
  T(b, 80, 692, 'Neither SE contains u. Pairing also removes v/N,', 's20 b terra'); T(b, 80, 718, 'which was masking the missing u.', 's20 b terra');
  T(b, 616, 576, 'v = question difficulty', 's16 m'); T(b, 616, 636, 'e = seed × question', 's16 m');
})();

/* slide 4: Q2 false-positive bars */
(function q2f() {
  const s = document.getElementById('q2f');
  const x = p => 330 + p / 100 * 440, y0 = 70, dy = 112;
  const base = g(s), un = g(s, 3), pa = g(s, 4);
  el('rect', { x: 330, y: 18, width: 22, height: 14, rx: 3, fill: C.navy2 }, base); T(base, 360, 31, 'unpaired', 's16');
  el('rect', { x: 470, y: 18, width: 22, height: 14, rx: 3, fill: C.terra }, pa); T(pa, 500, 31, 'paired', 's16');
  el('line', { x1: x(5), y1: 44, x2: x(5), y2: 612, stroke: C.ink2, 'stroke-dasharray': '4 5', 'stroke-width': 1.5 }, base);
  T(base, x(5) + 6, 606, 'nominal 5%', 's15 m');
  el('line', { x1: 330, y1: 616, x2: 770, y2: 616, stroke: C.ink2 }, base);
  [0, 25, 50, 75, 100].forEach(p => { el('line', { x1: x(p), y1: 616, x2: x(p), y2: 624, stroke: C.ink2 }, base); T(base, x(p), 644, p + '%', 's16 mid i2'); });
  D.fpr.forEach((r, i) => {
    const y = y0 + i * dy;
    T(base, 20, y + 20, r.name, 's18 b'); T(base, 20, y + 44, r.sub, 's15 m');
    el('rect', { x: 330, y, width: x(r.u) - 330, height: 26, rx: 3, fill: C.navy2 }, un);
    T(un, x(r.u) + 8, y + 20, r.u + '%', 's17 b i2');
    el('rect', { x: 330, y: y + 34, width: x(r.p) - 330, height: 30, rx: 3, fill: C.terra }, pa);
    T(pa, x(r.p) + 8, y + 57, r.p + '%', 's22 k terra');
  });
  T(pa, 20, 690, 'Not shown: Delphi log-prob 64%, 45%; accuracy 47% (DataDecide), 0%, 18% (Delphi).', 's16 m');
  T(pa, 20, 716, 'Paired SE is right for two fixed checkpoints; the error is reusing it for recipes.', 's17 b');
})();

/* slide 5a: calibrated threshold */
(function q3a() {
  const s = document.getElementById('q3a');
  const a = g(s);
  T(a, 266, 84, '30.6% <tspan style="fill:#6b635a;font-weight:400">→</tspan> <tspan style="fill:#2d6e6a">1.4%</tspan>', 's30 k mid terra', { style: 'font-size:56px' });
  T(a, 266, 122, 'same-recipe false positives, 72 seed pairs at 300M', 's17 mid i2'); T(a, 266, 146, 'exploratory', 's15 mid ochre');
  const grid = (ox, nBad, label) => {
    T(a, ox + 104, 176, label, 's17 b mid');
    for (let k = 0; k < 72; k++) { const cx = ox + (k % 9) * 26 + 2, cy = 200 + Math.floor(k / 9) * 24; el('circle', { cx, cy, r: 8.5, fill: k < nBad ? C.terra : 'none', stroke: k < nBad ? C.terra : C.grey, 'stroke-width': 1.5 }, a); }
  };
  grid(32, 22, 'item-SE rule: 22'); grid(290, 1, 'calibrated: 1');
  const b = g(s, 2);
  T(b, 24, 436, 'The cost · 276 pairs vs 1B', 't-sc');
  const rows = [['pairs it calls', 0.75, 0.61], ['right when it calls', 0.886, 0.919], ['right over all pairs', 0.67, 0.56]];
  rows.forEach(([n, u, c], i) => {
    const y = 470 + i * 70;
    T(b, 24, y + 18, n, 's17');
    el('rect', { x: 210, y, width: u * 230, height: 20, rx: 3, fill: C.navy2 }, b); T(b, 216 + u * 230, y + 16, String(u), 's16 i2');
    el('rect', { x: 210, y: y + 24, width: c * 230, height: 20, rx: 3, fill: C.teal }, b); T(b, 216 + c * 230, y + 40, String(c), 's16 b teal');
  });
  el('rect', { x: 24, y: 680, width: 18, height: 12, rx: 2, fill: C.navy2 }, b); T(b, 48, 691, 'item SE', 's15');
  el('rect', { x: 130, y: 680, width: 18, height: 12, rx: 2, fill: C.teal }, b); T(b, 154, 691, 'calibrated', 's15');
  T(b, 24, 722, 'Better only if a wrong call costs far more than no call.', 's16 b');
})();

/* slide 5b: blind forecasts */
(function q3b() {
  const s = document.getElementById('q3b');
  T(s, 24, 70, '55.7 vs 75.8', 's30 k terra', { style: 'font-size:52px' });
  T(s, 24, 104, 'power law vs constant, even without the law\'s worst cell', 's17 i2');
  T(s, 24, 128, '(with it: −333.4 against 79.5 for the constant)', 's17 i2');
  const x = v => 250 + (v - 50) / 40 * 250, y0 = 200, dy = 70;
  el('line', { x1: x(50), y1: 540, x2: x(90), y2: 540, stroke: C.ink2 }, s);
  [50, 60, 70, 80, 90].forEach(v => { el('line', { x1: x(v), y1: 540, x2: x(v), y2: 548, stroke: C.ink2 }, s); T(s, x(v), 568, v, 's16 mid i2'); });
  T(s, 500, 596, 'summed log-likelihood, 7 cells · higher is better', 's16 end m');
  const col = [C.grey, C.teal, C.navy2, C.grey, C.terra];
  D.blind.forEach((r, i) => {
    const y = y0 + i * dy;
    T(s, 24, y + 6, r.name, 's17' + (i === 4 ? ' b terra' : i === 1 ? ' b teal' : ''));
    el('line', { x1: x(50), y1: y, x2: x(90), y2: y, stroke: C.rule, 'stroke-width': .8 }, s);
    el('circle', { cx: x(r.trim), cy: y, r: 10, fill: col[i] }, s);
    if (r.all < 50) { el('path', { d: `M${x(52)},${y - 12} L${x(50) - 8},${y - 12}`, stroke: C.terra, 'stroke-width': 2.5 }, s); el('path', { d: `M${x(50) - 2},${y - 18} L${x(50) - 10},${y - 12} L${x(50) - 2},${y - 6}`, fill: 'none', stroke: C.terra, 'stroke-width': 2.5 }, s); T(s, x(51), y + 32, 'all 8 cells: −333.4, off scale', 's15 terra'); }
  });
  T(s, 24, 642, 'All methods scored on the same 7 cells.', 's15 m');
  T(s, 24, 690, 'Seed SD of HellaSwag and ARC-Easy at 10²¹ and 10²²,', 's16 m');
  T(s, 24, 714, 'forecast blind from budgets ≤ 6×10²⁰ (same-code seeds).', 's16 m');
})();

/* slide 5c: stopping policy */
(function q4() {
  const s = document.getElementById('q4');
  const box = (x, y, w, h, t, fill, fg) => { el('rect', { x, y, width: w, height: h, rx: 10, fill, stroke: C.navy2, 'stroke-width': 1.5 }, s); T(s, x + w / 2, y + h / 2 + 6, t, 's17 b mid', { style: `fill:${fg || C.ink}` }); };
  const arr = (d) => el('path', { d, fill: 'none', stroke: C.ink2, 'stroke-width': 2.2, 'marker-end': 'url(#ah)' }, s);
  const defs = el('defs', {}, s); const m = el('marker', { id: 'ah', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto' }, defs); el('path', { d: 'M0,0 L10,5 L0,10 z', fill: C.ink2 }, m);
  box(126, 24, 280, 48, 'train 1 seed pair', C.field);
  arr('M266,72 L266,104');
  el('path', { d: 'M266,108 L386,152 L266,196 L146,152 Z', fill: C.ochre3 || '#ead9b8', stroke: C.ochre, 'stroke-width': 2 }, s);
  T(s, 266, 148, 'gap clear of', 's16 b mid'); T(s, 266, 168, 'the posterior band?', 's16 b mid');
  arr('M386,152 L430,152'); T(s, 404, 142, 'yes', 's15 mid teal');
  box(432, 128, 92, 48, 'call it', C.teal, '#f1e8df');
  arr('M266,196 L266,226'); T(s, 280, 216, 'no', 's15 terra');
  box(126, 228, 280, 48, 'buy one more pair (≤ 3)', C.field);
  el('path', { d: 'M126,252 L60,252 L60,152 L140,152', fill: 'none', stroke: C.ink2, 'stroke-width': 2.2, 'marker-end': 'url(#ah)' }, s);
  T(s, 266, 352, '1.34 <tspan style="font-size:24px;font-weight:700;fill:#6b635a">pairs</tspan>', 's30 k mid teal', { style: 'font-size:52px' });
  T(s, 266, 380, 'on average: 55% fewer than a fixed 3', 's17 mid i2');
  T(s, 24, 428, 'error against the 300M three-seed decision · lower is better', 's16 m');
  const rows = [['fixed 1 pair', 7.13, C.navy2], ['fixed 2 pairs', 3.99, C.navy2], ['fixed 3 pairs', 0, C.navy2], ['policy, 1.34 pairs', 1.09, C.teal]];
  rows.forEach(([n, v, c], i) => { const y = 442 + i * 40; T(s, 24, y + 22, n, 's17' + (i === 3 ? ' b teal' : '')); el('rect', { x: 200, y: y + 6, width: Math.max(v / 8 * 260, 2), height: 22, rx: 3, fill: c }, s); T(s, 208 + v / 8 * 260, y + 24, v ? v.toFixed(2) + '%' : '0 by definition', 's17 b'); });
  T(s, 24, 626, '1B gain not established:', 's17 b terra'); T(s, 24, 650, 'interval −0.004 to +0.031 vs 2 pairs.', 's17 terra');
  T(s, 24, 690, 'Saving holds for one variant vs one control;', 's16 m'); T(s, 24, 714, 'ranking all 24 recipes saves only about 2%.', 's16 m');
})();

/* slide 6a: perplexity vs accuracy decisions */
(function q5a() {
  const s = document.getElementById('q5a');
  const x = v => 340 + (v - 0.3) / 0.6 * 480, axY = 606;
  const base = g(s);
  el('line', { x1: x(0.5), y1: 24, x2: x(0.5), y2: axY, stroke: C.grey, 'stroke-dasharray': '5 6', 'stroke-width': 1.5 }, base);
  T(base, x(0.5) + 6, 36, 'chance', 's15 m');
  el('line', { x1: x(0.3), y1: axY, x2: x(0.9), y2: axY, stroke: C.ink2 }, base);
  [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].forEach(v => { el('line', { x1: x(v), y1: axY, x2: x(v), y2: axY + 8, stroke: C.ink2 }, base); T(base, x(v), axY + 28, v.toFixed(1), 's16 mid i2'); });
  T(base, x(0.6), axY + 52, 'decision accuracy · higher is better', 's15 mid m');
  const L = D.llama, P24 = D.p24, P28 = D.p28;
  const s3 = v => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(3);
  const G = [
    { step: 1, y: 52, head: 'DataDecide · 300M → 1B (shared tasks)', rows: [['corpus perplexity', 0.370, C.terra], ['accuracy average', 0.822, C.navy]], diff: 'perplexity − accuracy: −0.45 [−0.66, −0.21]' },
    { step: 2, y: 176, head: `Marin Llama · 160M → 200M/6B (shared tasks, n=${L.n})`, rows: [['Uncheatable perplexity', L.unc, C.terra], ['task BPB', L.obe, C.terra2], ['accuracy average', L.acc, C.navy]], diff: `perplexity − accuracy: ${sign(L.diff[0])} [${sign(L.diff[1])}, ${sign(L.diff[2])}]` },
    { step: 3, y: 332, head: `Part 24 · 160M → Qwen3 360M (disjoint halves, n=${P24.n})`, rows: [['Uncheatable BPB', P24.unc, C.terra], ['same-skill BPB', P24.same_skill_bpb, C.teal], ['accuracy (half A)', P24.acc, C.navy]], diff: `acc − Unch: ${s3(P24.d_unc[0])} [${s3(P24.d_unc[1])}, ${s3(P24.d_unc[2])}] · vs same-skill: ${s3(P24.d_ss[0])}` },
    { step: 3, y: 488, head: `Part 28 · Qwen3 360M → 200M/6B (disjoint halves, n=${P28.n})`, rows: [['Uncheatable BPB', P28.unc, C.terra], ['accuracy (half A)', P28.acc, C.navy]], diff: `acc − Unch: ${s3(P28.d_unc[0])} [${s3(P28.d_unc[1])}, ${s3(P28.d_unc[2])}] (both near chance)` },
  ];
  G.forEach(gr => {
    const q = g(s, gr.step);
    T(q, 24, gr.y, gr.head, 's18 b');
    gr.rows.forEach(([n, v, c], i) => {
      const y = gr.y + 30 + i * 32;
      T(q, 44, y + 5, n, 's16');
      el('circle', { cx: x(v), cy: y, r: 9, fill: c }, q);
      T(q, x(v) + 15, y + 6, f3(v), 's18 k halo', { style: `fill:${c === C.terra2 ? C.terra : (c === C.teal ? C.tealt : c)}` });
    });
    const yb = gr.y + 30 + (gr.rows.length - 1) * 32 + 26;
    T(q, x(0.9), yb, gr.diff, 's15 b end terra halo');
  });
  const c2 = g(s, 3);
  T(c2, 24, 688, `Shared tasks favor accuracy (Part 9, first ${L.n} mixtures). Disjoint 7-vs-7 task-group halves (Parts 24 & 28)`, 's15 i2');
  T(c2, 24, 710, 'show no difference outside the interval vs Uncheatable; Part 24 same-skill BPB beats accuracy (0.670 vs 0.615).', 's15 i2');
})();

/* slide 6b: Qwen3 scatter */
(function q5b() {
  const s = document.getElementById('q5b');
  const P = D.qwen, xs = P.map(p => p[0]), ys = P.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const X = v => 110 + (x1 - v) / (x1 - x0) * 640, Y = v => 430 - (v - y0) / (y1 - y0) * 380;
  el('line', { x1: 100, y1: 440, x2: 760, y2: 440, stroke: C.ink2 }, s); el('line', { x1: 100, y1: 40, x2: 100, y2: 440, stroke: C.ink2 }, s);
  P.forEach(p => el('circle', { cx: X(p[0]), cy: Y(p[1]), r: 5, fill: C.navy2, opacity: .8 }, s));
  T(s, 760, 470, `Uncheatable BPB ${x1.toFixed(3)} → ${x0.toFixed(3)} · lower perplexity to the right`, 's16 end m');
  T(s, 96, 34, `accuracy average (${y0.toFixed(3)} to ${y1.toFixed(3)}) ↑`, 's16 m');
  const n = g(s);
  T(n, 110, 540, D.qwen_all.toFixed(2), 's30 k navy', { style: 'font-size:52px' });
  T(n, 110, 570, 'of pairs ordered alike', 's17 i2'); T(n, 110, 592, `(Spearman ${D.qwen_spearman_neg_bpb.toFixed(2)})`, 's17 i2');
  T(n, 420, 540, '0.98–0.99 <tspan style="font-size:26px;fill:#6b635a">vs</tspan> ≤ 0.89', 's30 k', { style: 'font-size:40px' });
  T(n, 420, 570, 'pairs a seed rerun keeps in order:', 's17 i2'); T(n, 420, 592, 'perplexity vs accuracy', 's17 i2');
  const t = g(s, 4);
  T(t, 24, 666, 'Perplexity has low rerun noise, yet orders 30% of pairs unlike accuracy;', 's20 b terra');
  T(t, 24, 694, "accuracy's own rerun noise explains part of that.", 's20 b terra');
})();

/* slide 7: 6x6 grid */
(function q6g() {
  const s = document.getElementById('q6g');
  const G = D.grid, all = G.flat(), lo = Math.min(...all), hi = Math.max(...all);
  const mix = (t) => { const a = [0x38, 0x5c, 0x8f], b = [0xd2, 0xc7, 0xb8]; return `rgb(${a.map((v, i) => Math.round(v * (1 - t) + b[i] * t)).join(',')})`; };
  const cx = 150, cy = 96, c = 72;
  for (let i = 0; i < 6; i++) {
    T(s, cx - 14, cy + i * c + 38, 'init ' + i, 's16 end i2');
    T(s, cx + i * c + 30, cy - 14, String(i), 's16 mid i2');
    for (let j = 0; j < 6; j++) el('rect', { x: cx + j * c + 2, y: cy + i * c + 2, width: c - 4, height: c - 4, rx: 5, fill: mix((G[i][j] - lo) / (hi - lo)) }, s);
  }
  T(s, cx + 216, 52, 'data order →', 's16 mid m');
  const ly = cy + 6 * c + 30;
  for (let k = 0; k < 40; k++) el('rect', { x: cx + k * 10.8, y: ly, width: 11.1, height: 16, fill: mix(k / 39) }, s);
  T(s, cx, ly + 40, lo.toFixed(3) + ' (lower loss)', 's15 m'); T(s, cx + 432, ly + 40, hi.toFixed(3), 's15 end m');
  T(s, cx + 216, ly + 70, 'Paloma-16 loss · seed SD ' + D.grid_sd.toFixed(4), 's16 mid i2');
})();

/* slide 7: variance shares */
(function q6s() {
  const s = document.getElementById('q6s');
  const bar = (y, lab, sh) => {
    T(s, 24, y - 14, lab, 's18 b');
    let x = 24; const W = 464;
    [['init', sh.init, C.ochre2, C.ink], ['data order', sh.data, C.navy2, C.ink], ['interaction', sh.inter, C.terra, '#f1e8df']].forEach(([n, v, col, fg]) => {
      const w = v * W; el('rect', { x, y, width: w - 2, height: 52, rx: 4, fill: col }, s);
      T(s, v < 0.1 ? x : x + w / 2, v < 0.1 ? y + 76 : y + 33, Math.round(v * 1000) / 10 + '%', v < 0.1 ? 's16 b' : 's18 b mid', { style: `fill:${v < 0.1 ? C.ink : fg}` });
      x += w;
    });
  };
  bar(90, 'Paloma-16', D.grid_shares); bar(230, 'in-domain Paloma', D.indomain_shares);
  [['init seed', C.ochre2], ['data order', C.navy2], ['interaction', C.terra]].forEach(([n, c], i) => { el('rect', { x: 24 + i * 150, y: 330, width: 18, height: 14, rx: 2, fill: c }, s); T(s, 48 + i * 150, 343, n, 's16'); });
  T(s, 24, 480, '49–66%', 's30 k terra', { style: 'font-size:56px' });
  T(s, 24, 512, 'interaction share: 57% Paloma-16, 49% in-domain,', 's17 i2');
  T(s, 24, 536, 'median 66% over the 16 Paloma subsets', 's17 i2');
  T(s, 24, 600, 'Init and data order swap between metrics;', 's17 b'); T(s, 24, 624, 'with 5 df each, neither can be called larger.', 's17 b');
})();
/* slide 8: conclusions, one row per question */
(function concl() {
  const s = document.getElementById('concl');
  const R = [
    ['Q1', 'Average many evals, not one high-SNR eval', 'share of recipe pairs ordered like the large size', 'one eval', '0.51–0.60', 'average', '0.78–0.82', C.navy, 0],
    ['Q2', 'Judge recipe gaps by seed noise, not item SE', 'if paired item SE compared recipes; 5 settings', 'nominal', '5%', 'actual, paired item SE', '73–87%', C.terra, 0],
    ['Q3', 'Calibrate tie thresholds on seed repeats', 'same-recipe false calls at 300M; abstains more often', 'item SE rule', '31%', 'seed-calibrated', '1.4%', C.navy, 1],
    ['Q4', 'Buy another seed pair only near the bar', 'seed pairs per comparison; gain at 1B not established', 'fixed', '3', 'stopping rule', '1.34', C.navy, 1],
    ['Q5', 'Match the eval to the target skills', 'P24/28 disjoint vs Unch: −0.024, −0.003 · P9 shared: 0.57 vs 0.71', 'P24 acc half A', '0.615', 'P24 same-skill', '0.670', C.navy, 0],
    ['Q6', 'Share init and data seeds; match hardware', 'PyTorch d512: 49–66% interaction; match hardware across arms', 'independent', '1×', 'shared: less variance', '2.0–2.9×', C.tealt, 1],
  ];
  const top = 20, h = 116, lx = 680, rx = 945;
  R.forEach(([q, act, sub, ll, lv, rl, rv, col, exp], i) => {
    const p = g(s, 1), y = top + i * h + h / 2;
    if (i) el('line', { x1: 24, x2: 1008, y1: top + i * h, y2: top + i * h, stroke: C.rule }, p);
    el('circle', { cx: 50, cy: y, r: 24, fill: C.terra }, p); T(p, 50, y + 7, q, 's18 k mid', { style: 'fill:#f1e8df' });
    T(p, 92, y - 6, act, 's22 b'); T(p, 92, y + 22, sub, 's16 m');
    T(p, lx, y - 24, ll, 's15 mid m'); T(p, lx, y + 14, lv, 's30 k mid i2');
    T(p, rx, y - 24, rl, 's15 mid m'); T(p, rx, y + 14, rv, 's30 k mid', { style: `fill:${col}` });
    el('line', { x1: lx + 84, x2: rx - 96, y1: y + 3, y2: y + 3, stroke: C.navy2, 'stroke-width': 3, 'stroke-linecap': 'round' }, p);
    el('path', { d: `M${rx - 98},${y - 5} L${rx - 84},${y + 3} L${rx - 98},${y + 11} Z`, fill: C.navy2 }, p);
    if (exp) T(p, rx, y + 40, 'EXPLORATORY', 's15 b mid ochre', { 'letter-spacing': '1.5' });
  });
})();
})();
