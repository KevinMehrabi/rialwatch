// Run `node scripts/render-link-preview.cjs` to refresh the two checked-in PNGs.
// Open the SVGs as documents so Chromium can load the site's local webfonts.
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

async function render() {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    for (const name of ['rialwatch-preview', 'rialwatch-preview-landscape']) {
      const file = path.join(__dirname, 'link-preview', name + '.svg');
      await page.goto(pathToFileURL(file).href);
      const size = await page.evaluate(async () => {
        const svg = document.documentElement;
        for (const label of svg.querySelectorAll('text')) {
          const { fontWeight, fontSize, fontFamily } = getComputedStyle(label);
          const faces = await document.fonts.load(`${fontWeight} ${fontSize} ${fontFamily}`, label.textContent);
          if (!faces.length) throw new Error(`Missing preview font: ${fontFamily}`);
        }
        await document.fonts.ready;
        return { width: svg.width.baseVal.value, height: svg.height.baseVal.value };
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
