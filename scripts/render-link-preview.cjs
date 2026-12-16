// Run `node scripts/render-link-preview.cjs` to regenerate the checked-in card.
// The publishing pipeline only needs the JPEG.
const { readFileSync } = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const assets = path.resolve(__dirname, '../assets');
function embed(file, type) {
  return `data:${type};base64,${readFileSync(path.join(assets, file)).toString('base64')}`;
}

async function render() {
  const browser = await chromium.launch();
  try {
    const viewport = { width: 1760, height: 320 };
    const page = await browser.newPage({ viewport });
    await page.setContent(`<!doctype html>
      <style>
        @font-face { font-family: Fraunces; src: url("${embed('fonts/fraunces-latin.woff2', 'font/woff2')}"); font-weight: 600 700; }
        @font-face { font-family: Plex; src: url("${embed('fonts/ibm-plex-sans-latin.woff2', 'font/woff2')}"); font-weight: 400 700; }
        body {
          margin: 0; height: 100vh; display: grid; align-items: center;
          grid-template-columns: 1fr 644px 1fr; white-space: nowrap;
          background: radial-gradient(ellipse at 47% 0%, #153a32, #08271e 68%, #061d15);
          color: #fff9eb;
        }
        canvas { position: absolute; inset: 0; z-index: -1; }
        .coin {
          justify-self: end; width: 228px; height: 228px;
          mask: url("${embed('rwicon_white.svg', 'image/svg+xml')}") no-repeat center / contain;
          background: linear-gradient(145deg, #eab252 10%, #ffe7a9 44%, #e6ab4d 90%);
        }
        .brand { justify-self: center; font: 700 133px/1 Fraunces; letter-spacing: -.027em; }
        .pair {
          justify-self: start; font: 560 84px/1 Plex; letter-spacing: -.032em;
          color: #a8e3d0; transform: translateY(7px);
        }
        .pair span { color: #eec671; margin: 0 .025em; }
      </style>
      <canvas width="${viewport.width}" height="${viewport.height}"></canvas>
      <div class="coin"></div>
      <div class="brand">RialWatch</div>
      <div class="pair">USD<span>/</span>IRR</div>`);

    await page.evaluate(async () => {
      await document.fonts.ready;
      // Show the full wordmark alone when a client crops the banner to 16:9 or 2:1.
      const bounds = selector => document.querySelector(selector).getBoundingClientRect();
      const name = bounds('.brand');
      const inset = (innerWidth - innerHeight * 16 / 9) / 2;
      if (name.left < inset || name.right > innerWidth - inset ||
          bounds('.coin').right > innerWidth / 2 - innerHeight ||
          bounds('.pair').left < innerWidth / 2 + innerHeight) {
        throw new Error('A landscape preview would clip the lettering or show a partial coin');
      }

      // Fine engraved lines sweep around the coin and under the lettering.
      const ctx = document.querySelector('canvas').getContext('2d');
      const ink = ctx.createLinearGradient(0, 0, innerWidth, 0);
      ink.addColorStop(0, '#75dcba99');
      ink.addColorStop(.28, '#66deb94a');
      ink.addColorStop(.51, '#65dfb924');
      ink.addColorStop(.78, '#65dfb949');
      ink.addColorStop(1, '#68dfb89c');

      // Each control point gives x, y, and the vertical spread of the lines there.
      function engrave(color, width, count, points) {
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        for (let i = 0; i < count; i++) {
          const offset = i / (count - 1) - .5;
          const curve = points.map(([x, y, spread]) => [x, y + spread * offset]);
          ctx.beginPath();
          ctx.moveTo(...curve[0]);
          for (let j = 1; j < curve.length; j += 3) {
            ctx.bezierCurveTo(...curve[j], ...curve[j + 1], ...curve[j + 2]);
          }
          ctx.stroke();
        }
      }
      engrave(ink, 1.8, 25, [
        [-30, 205, 420], [195, -85, 216], [270, 377, -124], [620, 301, -105],
        [970, 225, -86], [1080, 293, 100], [1340, 285, 96],
        [1600, 277, 92], [1630, 156, -158], [1800, 75, -310],
      ]);
      engrave('#f7c55668', 1.9, 4, [
        [-20, 204, 75], [171, -15, 28], [272, 340, -75], [624, 300, -26],
        [976, 260, 23], [1050, 265, 30], [1360, 305, -40],
        [1670, 345, -110], [1610, 100, 40], [1820, 90, 126],
      ]);
      ctx.globalAlpha = .33;
      engrave(ink, 1.6, 21, [
        [-30, 280, 350], [204, 158, -215], [218, -30, 14], [540, 14, 107],
        [862, 58, 200], [955, 62, -154], [1230, 17, -115],
        [1505, -28, -76], [1675, 96, 72], [1840, 270, 380],
      ]);
    });
    await page.screenshot({ path: path.join(assets, 'rialwatch-banner.jpg'), quality: 93 });
  } finally {
    await browser.close();
  }
}

render().catch(error => { console.error(error); process.exitCode = 1; });
