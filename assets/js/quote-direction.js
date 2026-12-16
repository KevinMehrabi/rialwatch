// The saved preference affects presentation only. All inputs are rials per dollar.
const RialQuote = (() => {
  'use strict';
  const toggle = document.querySelector('.quote-toggle');
  const key = 'rw-pair';
  const inversePair = 'IRR/USD';
  const defaultPair = 'USD/IRR';
  const title = document.title;
  let pair = defaultPair;
  const inverse = () => pair === inversePair;
  const unit = () => inverse() ? 'USD per IRR' : 'IRR per USD';
  function rate(value) {
    const raw = Number(value);
    if (!Number.isFinite(raw) || raw <= 0) return null;
    return inverse() ? 1 / raw : raw;
  }
  const format = (value, digits = 6) => {
    if (value == null || !Number.isFinite(value)) return 'Unavailable';
    // Significant digits keep even small nonzero changes visible without exponent notation.
    return value.toLocaleString('en-US', inverse() ? {maximumSignificantDigits:digits} : {maximumFractionDigits:0});
  };
  const change = value => (value < 0 ? '−' : value > 0 ? '+' : '') + format(Math.abs(value), 4);
  function gap(percent) {
    if (percent == null || !Number.isFinite(Number(percent)) || percent <= -100) return null;
    return inverse() ? -100 * percent / (100 + Number(percent)) : Number(percent);
  }
  function quoteRow(row) {
    return {...row, fix:rate(row.fix), p25:rate(inverse() ? row.p75 : row.p25), p75:rate(inverse() ? row.p25 : row.p75)};
  }
  function savedPair() {
    try { return localStorage.getItem(key) === inversePair ? inversePair : defaultPair; }
    catch (_) { return pair; }
  }
  function start(onChange) {
    const card = document.querySelector('#primary-benchmark, #daily-quote');
    const dispersion = document.getElementById('daily-dispersion');
    const originalDispersion = dispersion?.textContent;
    function render(next) {
      pair = next;
      document.documentElement.dataset.pair = pair;
      document.title = title.replace(defaultPair, pair);
      toggle.querySelectorAll('button').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.pair === pair)));
      document.querySelectorAll('[data-quote-pair]').forEach(node => node.textContent = pair);
      document.querySelectorAll('[data-quote-unit]').forEach(node => node.textContent = unit());
      document.querySelectorAll('[data-rate]').forEach(node => node.textContent = format(rate(node.dataset.rate)));
      const scale = card.querySelector('[data-million]');
      const main = card.querySelector('.primary-rate-value [data-rate], .metric-value [data-rate]');
      if (scale) scale.textContent = inverse() && main ? `1,000,000 IRR ≈ ${format(rate(main.dataset.rate) * 1e6)} USD` : '';
      const row = quoteRow(card.dataset);
      card.querySelector('[data-quote-band]').textContent = [row.p25, row.p75].map(v => v === null ? 'N/A' : format(v)).join(' – ');
      if (dispersion) {
        dispersion.textContent = inverse() && row.fix && row.p25 && row.p75 && originalDispersion !== 'N/A'
          ? `${((row.p75-row.p25)/row.fix*100).toFixed(2)}%` : originalDispersion;
      }
      onChange?.(row);
    }
    render(savedPair());
    toggle.hidden = false;
    toggle.addEventListener('click', event => {
      const next = event.target.closest('button')?.dataset.pair;
      if (!next || next === pair) return;
      try { localStorage.setItem(key, next); } catch (_) { /* Switching works without storage. */ }
      render(next);
    });
    window.addEventListener('pageshow', event => {
      if (event.persisted && savedPair() !== pair) render(savedPair());
    });
  }
  if (document.getElementById('daily-quote')) start();
  return {start, inverse, unit, rate, format, change, gap, quoteRow};
})();
