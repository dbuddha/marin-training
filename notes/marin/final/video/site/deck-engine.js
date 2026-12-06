/* Step engine for 1920x1080 HTML decks.
   <section class="slide" data-steps="N"> ... </section>
   [data-step="a"]   visible from step a;  [data-step="a-b"] visible for a..b
   [data-dim="a"]    dimmed at step a only; [data-dim="a-b"] dimmed for a..b
   <span class="count" data-to="9.77" data-dec="2"> counts up when its step shows
   <aside class="notes"> speaker notes; split steps with <b>Click.</b>
   URL: #slide.step   ?export=1 final state, no motion   ?print=1 all slides   ?draft=1 draft tags   ?record=1 deck.record/scrub for video
   Keys: arrows/space/enter, Home/End, 1-9, N notes, E end of slide, F fullscreen. */
(() => {
  const Q = new URLSearchParams(location.search);
  const EXPORT = Q.has('export') || Q.has('print'), PRINT = Q.has('print');
  if (EXPORT) document.body.classList.add('export');
  if (Q.has('draft')) document.body.classList.add('draft');
  const RECORD = Q.has('record');
  if (RECORD) document.body.classList.add('record');
  const stage = document.getElementById('stage');
  const slides = [...document.querySelectorAll('.slide')];
  let cur = 0, step = 1;
  const nsteps = s => +s.dataset.steps || 1;
  const range = (v, single) => { const [a, b] = v.split('-'); return [+a, b === undefined ? (single ? +a : Infinity) : +b]; };

  function fit() {
    if (PRINT) return;
    const k = Math.min(innerWidth / 1920, innerHeight / 1080);
    stage.style.transform = `translate(${(innerWidth - 1920 * k) / 2}px,${(innerHeight - 1080 * k) / 2}px) scale(${k})`;
  }
  function countUp(el, on) {
    const to = +el.dataset.to, dec = +(el.dataset.dec || 0);
    const fmt = v => v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
    if (!on) { el.textContent = fmt(0); el._done = false; return; }
    if (el._done) return;
    el._done = true;
    if (EXPORT) { el.textContent = fmt(to); return; }
    if (RECORD) { el._rec = { to, fmt }; el.textContent = fmt(0); return; }
    const t0 = performance.now();
    const tick = t => { const u = Math.min(1, (t - t0) / 1100); el.textContent = fmt(to * (1 - Math.pow(1 - u, 3))); if (u < 1 && el._done) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }
  function apply(slide, s) {
    slide.dataset.s = s;
    slide.querySelectorAll('[data-step]').forEach(el => { const [a, b] = range(el.dataset.step); el.classList.toggle('on', s >= a && s <= b); });
    slide.querySelectorAll('[data-dim]').forEach(el => { const [a, b] = range(el.dataset.dim, true); el.classList.toggle('dim', s >= a && s <= b); });
    slide.querySelectorAll('.count').forEach(el => { const h = el.closest('[data-step]'); countUp(el, !h || h.classList.contains('on')); });
  }
  const nav = document.getElementById('nav'), prog = document.getElementById('prog'), notes = document.getElementById('notes');
  function renderNav() {
    const total = slides.reduce((a, s) => a + nsteps(s), 0);
    const done = slides.slice(0, cur).reduce((a, s) => a + nsteps(s), 0) + step;
    prog.style.width = `${100 * done / total}%`;
    nav.querySelector('.dots').innerHTML = slides.map((_, j) => `<span class="dot${j === cur ? ' cur' : ''}" data-j="${j}"></span>`).join('');
    nav.querySelector('.where').textContent = `${cur + 1} / ${slides.length} · step ${step} / ${nsteps(slides[cur])}`;
    const n = slides[cur].querySelector('aside.notes');
    notes.innerHTML = n ? n.innerHTML : '';
  }
  function go(i, s, push = true) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    s = Math.max(1, Math.min(nsteps(slides[i]), s));
    slides.forEach((el, j) => { el.classList.toggle('active', j === i); el.classList.toggle('before', j < i); });
    cur = i; step = s; apply(slides[i], s);
    if (push) history.replaceState(null, '', `${location.pathname}${location.search}#${i + 1}.${s}`);
    renderNav();
  }
  const next = () => step < nsteps(slides[cur]) ? go(cur, step + 1) : go(cur + 1, 1);
  const prev = () => step > 1 ? go(cur, step - 1) : (cur > 0 ? go(cur - 1, nsteps(slides[cur - 1])) : null);
  nav.addEventListener('click', e => {
    const d = e.target.closest('.dot'); if (d) go(+d.dataset.j, 1);
    const act = e.target.dataset.act;
    if (act === 'notes') notes.classList.toggle('show'); if (act === 'prev') prev(); if (act === 'next') next();
    e.stopPropagation();
  });
  addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key;
    if (['ArrowRight', ' ', 'PageDown', 'Enter', 'ArrowDown'].includes(k)) { e.preventDefault(); next(); }
    else if (['ArrowLeft', 'PageUp', 'Backspace', 'ArrowUp'].includes(k)) { e.preventDefault(); prev(); }
    else if (k === 'Home') go(0, 1);
    else if (k === 'End') go(slides.length - 1, nsteps(slides[slides.length - 1]));
    else if (/^[1-9]$/.test(k)) go(+k - 1, 1);
    else if (k === 'n' || k === 'N') notes.classList.toggle('show');
    else if (k === 'e' || k === 'E') go(cur, nsteps(slides[cur]));
    else if (k === 'f' || k === 'F') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  });
  stage.addEventListener('click', e => { if (e.target.closest('a')) return; e.shiftKey ? prev() : next(); });
  const tip = document.getElementById('tip');
  document.addEventListener('mousemove', e => {
    const t = e.target.closest && e.target.closest('[data-tip]');
    if (!t || EXPORT) { tip.style.opacity = 0; return; }
    tip.innerHTML = t.dataset.tip; tip.style.opacity = 1;
    tip.style.left = Math.min(innerWidth - 380, e.clientX + 16) + 'px'; tip.style.top = (e.clientY + 18) + 'px';
  });
  /* record mode: deterministic frames for video export */
  let recAnims = [], recCounts = [];
  const flush = () => document.body.getBoundingClientRect();
  function record(i, s, fi, fs) {
    document.body.classList.add('notrans'); flush();
    if (fi < 0) go(0, 1, false);
    else go(fi, fs, false);
    document.querySelectorAll('.count').forEach(el => { if (el._done && el._rec) el.textContent = el._rec.fmt(el._rec.to); el._recNew = false; });
    const before = new Set(document.querySelectorAll('.count'));
    before.forEach(el => { el._was = !!el._done; });
    flush(); document.body.classList.remove('notrans'); flush();
    go(i, s, false);
    flush();
    recCounts = [...document.querySelectorAll('.count')].filter(el => el._done && !el._was && el._rec);
    recAnims = document.getAnimations();
    let end = 0;
    recAnims.forEach(a => {
      a.pause(); a.currentTime = 0;
      const e = a.effect && a.effect.getComputedTiming().endTime;
      if (Number.isFinite(e)) end = Math.max(end, e);
    });
    document.querySelectorAll('svg').forEach(v => { if (v.pauseAnimations) { v.pauseAnimations(); v.setCurrentTime(0); } });
    if (recCounts.length) end = Math.max(end, 1100);
    return Math.round(end);
  }
  function scrub(t) {
    recAnims.forEach(a => { a.currentTime = t; });
    document.querySelectorAll('svg').forEach(v => { if (v.setCurrentTime) v.setCurrentTime(t / 1000); });
    recCounts.forEach(el => { const u = Math.min(1, t / 1100); el.textContent = el._rec.fmt(el._rec.to * (1 - Math.pow(1 - u, 3))); });
    return t;
  }
  window.deck = { go, next, prev, EXPORT, record, scrub };
  addEventListener('resize', fit); fit();
  if (PRINT) { slides.forEach(s => { s.classList.add('active'); apply(s, nsteps(s)); }); return; }
  const m = location.hash.match(/^#(\d+)(?:\.(\d+))?/);
  go(m ? +m[1] - 1 : 0, m && m[2] ? +m[2] : 1, !!m);
})();
