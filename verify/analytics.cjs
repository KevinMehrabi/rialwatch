// Test production host behavior entirely offline, including the Google tag.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');

(async () => {
  const browser = await chromium.launch(process.env.PW_CHROMIUM ? { executablePath: process.env.PW_CHROMIUM } : {});
  try {
    const page = await browser.newPage({ viewport: { width: 320, height: 568 } });
    const tags = [];
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.hostname === 'www.googletagmanager.com') {
        tags.push(url.searchParams.get('id'));
        return route.fulfill({ contentType: 'text/javascript', body: '' });
      }
      if (route.request().isNavigationRequest()) {
        return route.fulfill({ contentType: 'text/html', body: fs.readFileSync('templates/layout.html', 'utf8') });
      }
      if (url.pathname === '/assets/js/analytics.js') {
        const source = fs.readFileSync('assets/js/analytics.js', 'utf8');
        return route.fulfill({ contentType: 'text/javascript', body: source.replace("const id = '';", "const id = 'G-TEST123456';") });
      }
      if (url.pathname === '/assets/css/dashboard.css') {
        return route.fulfill({ path: '.' + url.pathname });
      }
      return route.abort();
    });
    await page.goto('http://localhost/');
    const dialog = page.locator('#analytics-choice');
    assert.equal(await dialog.isVisible(), false);
    await page.goto('https://rialwatch.com/?private=test');
    assert.equal(await dialog.isVisible(), true);
    assert(await dialog.evaluate(el => el.scrollWidth <= el.clientWidth));
    await page.getByText('Decline').click();
    await page.reload();
    assert.equal(await dialog.isVisible(), false);
    assert.equal(tags.length, 0);
    const settings = page.locator('#analytics-settings');
    await settings.click();
    const allow = page.getByText('Allow Analytics');
    await allow.click();
    await page.waitForFunction(() => window.dataLayer);
    await settings.click();
    await allow.click();
    assert.equal(tags.length, 1);
    const config = await page.evaluate(() => Array.from(window.dataLayer[2]));
    assert.equal(config[1], tags[0]);
    assert.equal(config[2].page_location, 'https://rialwatch.com/');
    await page.reload();
    assert.equal(tags.length, 2);
    await page.evaluate(() => { document.cookie = '_ga=example; Path=/; Domain=rialwatch.com'; });
    await settings.click();
    await Promise.all([page.waitForEvent('load'), page.getByText('Decline').click()]);
    assert.equal(tags.length, 2);
    assert.equal(await page.evaluate(() => document.cookie), '');
    console.log('Analytics consent checks passed.');
  } finally {
    await browser.close();
  }
})();
