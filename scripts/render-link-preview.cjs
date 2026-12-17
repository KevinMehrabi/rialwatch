// Run `node scripts/render-link-preview.cjs` after editing the vector artwork.
// The site publishes only the PNGs. Both SVGs contain outlined lettering.
const { readFileSync } = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

async function render() {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    for (const name of ['rialwatch-preview', 'rialwatch-preview-landscape']) {
      const svg = readFileSync(path.join(__dirname, 'link-preview', name + '.svg'));
      await page.setContent(`<style>body{margin:0}img{display:block}</style><img src="data:image/svg+xml;base64,${svg.toString('base64')}">`);
      const size = await page.locator('img').evaluate(async image => {
        await image.decode();
        return { width: image.naturalWidth, height: image.naturalHeight };
      });
      await page.setViewportSize(size);
      await page.screenshot({ path: path.join(__dirname, '../assets', name + '.png') });
    }
  } finally {
    await browser.close();
  }
}

render().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
