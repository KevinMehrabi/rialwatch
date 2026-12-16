// Run against a built dashboard with daily history: node verify/quote-direction.cjs http://localhost:8000/
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const url = process.argv[2] || 'http://127.0.0.1:8765/';
const number = text => Number(text.replace(/[,▲▼ %]/g, '').replace('−', '-').replace('–', ''));
function close(actual, expected, tolerance = Math.abs(expected)*0.000005) {
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance, `${actual} should be close to ${expected}`);
}

(async () => {
  const browser = await chromium.launch(process.env.PW_CHROMIUM ? {executablePath:process.env.PW_CHROMIUM} : {});
  try {
    const errors = [];
    const page = await browser.newPage({viewport:{width:1280,height:920}});
    page.on('pageerror', error => errors.push(error.message));
    const text = selector => page.locator(selector).first().innerText();
    const direct = page.getByRole('button', {name:/^USD\/IRR/});
    const inverse = page.getByRole('button', {name:/^IRR\/USD/});
    await page.goto(url);
    await page.waitForSelector('#historyChart .chart-line');
    await page.waitForSelector('.ledger-date');
    assert.equal(await direct.getAttribute('aria-pressed'), 'true');
    const latest = await page.locator('#primary-benchmark').evaluate(node => ({...node.dataset}));
    const original = await text('.primary-rate-value');
    close(number(original), +latest.fix, .5);
    const coinSelector = '.reading-card:has(.unit-label:text("IRR per coin")) .reading-value';
    const coin = await text(coinSelector);
    await page.locator('[data-history-window="7"]').click();
    const range = await text('#historyRangeSummary');
    const path = await page.locator('#historyChart .chart-line').getAttribute('d');
    const spark = await page.locator('svg[data-inverse-points] polyline').evaluateAll(nodes => nodes.map(n => n.getAttribute('points')));
    await page.locator('#ledger-more').click();
    const count = await page.locator('.ledger-date').count();
    await inverse.press('Space');
    assert.equal(await inverse.getAttribute('aria-pressed'), 'true');
    assert.match(await page.title(), /^IRR\/USD/);
    assert.doesNotMatch(await text('main'), /IRR per USD|NaN|Infinity/);
    close(number(await text('.primary-rate-value')), 1/latest.fix);
    close(number(await text('#primary-change strong')), 1/latest.fix - 1/latest.previous, Math.abs(1/latest.fix - 1/latest.previous)*.0005);
    close(number(await text('.change-pill')), (latest.previous/latest.fix-1)*100, .051);
    assert.equal(await text('#historyRangeSummary'), range);
    assert.notEqual(await page.locator('#historyChart .chart-line').getAttribute('d'), path);
    assert.equal(await page.locator('.ledger-date').count(), count);
    close(number(await text('.ledger-table tbody tr td:nth-child(2)')), 1/latest.fix);
    const band = (await text('[data-quote-band]')).split(' – ').map(number);
    close(band[0], 1/latest.p75);
    close(band[1], 1/latest.p25);
    await page.locator('#historyChart').press('End');
    close(number(await text('#tooltip-value')), 1/latest.fix);
    assert.match(await text('#chart-announcement'), /USD per IRR/);
    const cards = await page.locator('.indicator-card').evaluateAll(cards => cards.map(card => ({
      rates:[...card.querySelectorAll('[data-rate]')].map(node => Number(node.dataset.rate)),
      metric:card.querySelector('.indicator-value-main').innerText,
    })));
    cards.forEach(({rates,metric}, i) => {
      if (rates.length !== 2) return;
      const [street, peer] = rates.map(rate => 1/rate);
      const expected = i<2 ? (street/peer-1)*100 : i<4 ? (peer/street-1)*100 : street-peer;
      close(number(metric), expected, i<4 ? .051 : Math.abs(expected)*.0005);
    });
    assert.equal(await text(coinSelector), coin);
    assert.ok(await page.locator('svg[data-inverse-points]').evaluateAll(nodes => nodes.every(n =>
      n.querySelector('polyline').getAttribute('points') === n.dataset.inversePoints)));
    await direct.click();
    assert.equal(await text('.primary-rate-value'), original);
    assert.deepEqual(await page.locator('svg[data-inverse-points] polyline').evaluateAll(nodes => nodes.map(n => n.getAttribute('points'))), spark);
    await inverse.click();
    await page.reload();
    assert.equal(await inverse.getAttribute('aria-pressed'), 'true');
    await page.waitForSelector('#historyChart .chart-line');
    for (const width of [320,360,375,390,430,768,900,1024,1280]) {
      await page.setViewportSize({width,height:920});
      await page.evaluate(async () => {
        await document.fonts.ready;
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      });
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth<=innerWidth), `Overflow at ${width}`);
      assert.ok(await page.locator('.reading-value, .primary-rate-value').evaluateAll(nodes =>
        nodes.every(n => n.clientHeight <= parseFloat(getComputedStyle(n).lineHeight)+1)), `Wrapped rate at ${width}`);
    }
    await page.locator('.ledger-date').first().click();
    await page.waitForSelector('#daily-quote');
    assert.equal(await inverse.getAttribute('aria-pressed'), 'true');
    close(number(await text('.metric-value')), 1/latest.fix);
    assert.match(await text('.source-summary thead'), /USD PER IRR/i);
    for (const [raw, display] of await page.locator('.source-summary [data-rate]').evaluateAll(nodes => nodes.map(n => [n.dataset.rate,n.innerText]))) {
      close(number(display), 1/raw);
    }
    await direct.click();
    assert.equal(await text('.metric-value'), original);
    await page.goto(url);
    assert.equal(await direct.getAttribute('aria-pressed'), 'true');

    // Force an asymmetric change, a recovered point, and a different regional comparison base.
    const previousDay = new Date(Date.parse(latest.date) - 2*86400000).toISOString().slice(0,10);
    const recoveredDay = new Date(Date.parse(latest.date) - 86400000).toISOString().slice(0,10);
    const series = [{date:previousDay,fix:latest.fix/1.25}, {date:latest.date,fix:+latest.fix}];
    await page.route('**/api/series.json*', r => r.fulfill({json:{rows:series}}));
    await page.route('**/api/chart_history.json*', r => r.fulfill({json:{
      rows:[{date:recoveredDay,kind:'historical_archive',fix:2000000}]
    }}));
    await page.route('**/api/regional_market_signals_card.json*', r => r.fulfill({json:{cards:[
      {basket_name:'Test', weighted_rate:2500000, median_rate:2000000, spread_vs_benchmark_pct:25, display_state:'publish'},
      {basket_name:'Unavailable', weighted_rate:null, median_rate:null, spread_vs_benchmark_pct:null, display_state:'monitor'}
    ]}}));
    await page.reload();
    await page.waitForSelector('.regional-row');
    await page.waitForSelector('#historyChart .chart-line');
    close(number(await text('.change-pill')), 25);
    await inverse.click();
    close(number(await text('.change-pill')), -20);
    close(number(await text('.regional-rate')), 1/2500000);
    close(number(await text('.regional-spread')), -20);
    assert.equal(await page.locator('.regional-rate').last().innerText(), 'Unavailable');
    assert.equal(await page.locator('.ledger-date').count(), 2);
    await page.locator('#historyChart').press('ArrowLeft');
    assert.match(await text('#readout-date'), /Recovered/);
    close(number(await text('#readout-value')), 1/2000000);

    // A missing chart feed or blocked local storage must not disable the embedded quote.
    const offline = await browser.newPage();
    offline.on('pageerror', error => errors.push(error.message));
    await offline.addInitScript(() => Object.defineProperty(window, 'localStorage', {get() { throw new Error('Storage blocked'); }}));
    await offline.route('**/api/**', route => route.abort());
    await offline.goto(url);
    await offline.getByRole('button', {name:/^IRR\/USD/}).click();
    close(number(await offline.locator('.primary-rate-value').innerText()), 1/latest.fix);
    assert.doesNotMatch(await offline.locator('main').innerText(), /IRR per USD|NaN|Infinity/);
    const staticPage = await browser.newPage({javaScriptEnabled:false});
    await staticPage.goto(url);
    assert.ok(await staticPage.locator('.quote-toggle').isHidden());
    assert.equal(await staticPage.locator('.primary-rate-value').innerText(), original);
    assert.deepEqual(errors, []);
    console.log('PASS: both currency directions, changes, bands, chart, gaps, spreads, history, daily pages, saved preference, and fallbacks.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
