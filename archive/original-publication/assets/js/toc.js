/* Sticky, collapsible table of contents with active-section highlighting; print helpers. */
(function () {
  'use strict';
  const toc = document.getElementById('toc');
  const list = toc.querySelector('ol');
  const heads = [...document.querySelectorAll('main h2[id]')];
  list.innerHTML = heads.map(h => {
    const l = h.querySelector('.sec'), t = [...h.childNodes].filter(n => !(n.classList && n.classList.contains('sec'))).map(n => n.textContent).join('').trim();
    return `<li><a href="#${h.id}"><span class="l">${l ? l.textContent : ''}</span><span>${t}</span></a></li>`;
  }).join('');
  const links = new Map([...list.querySelectorAll('a')].map(a => [a.getAttribute('href').slice(1), a]));
  const btn = toc.querySelector('.toc-toggle');
  const wide = () => window.matchMedia('(min-width: 1280px)').matches;
  function sync() {
    const open = wide() ? !toc.classList.contains('collapsed') : toc.classList.contains('open');
    btn.setAttribute('aria-expanded', open); btn.textContent = open ? 'Hide' : 'Contents';
  }
  btn.addEventListener('click', () => { toc.classList.toggle(wide() ? 'collapsed' : 'open'); sync(); });
  list.addEventListener('click', e => { if (e.target.closest('a') && !wide()) { toc.classList.remove('open'); sync(); } });
  window.matchMedia('(min-width: 1280px)').addEventListener('change', sync);
  sync();
  // active section: the last heading above 30% of the viewport
  let ticking = false;
  function update() {
    ticking = false;
    const mark = window.innerHeight * 0.3; let cur = heads[0];
    for (const h of heads) { if (h.getBoundingClientRect().top <= mark) cur = h; else break; }
    links.forEach(a => { a.classList.remove('active'); a.removeAttribute('aria-current'); });
    const a = cur && links.get(cur.id);
    if (a) { a.classList.add('active'); a.setAttribute('aria-current', 'true'); }
  }
  window.addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
  update();
  // print: expand collapsible material so the full article prints
  const opened = [];
  window.addEventListener('beforeprint', () => document.querySelectorAll('details:not([open])').forEach(d => { d.open = true; opened.push(d); }));
  window.addEventListener('afterprint', () => { opened.forEach(d => (d.open = false)); opened.length = 0; });
})();
