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
    const page = await browser.newPage({ viewport: { width: 1600, height: 320 } });
    await page.setContent(`<!doctype html>
      <style>
        @font-face { font-family: Fraunces; src: url("${embed('fonts/fraunces-latin.woff2', 'font/woff2')}"); font-weight: 600 700; }
        @font-face { font-family: Plex; src: url("${embed('fonts/ibm-plex-sans-latin.woff2', 'font/woff2')}"); font-weight: 400 700; }
        body {
          margin: 0; height: 100vh; padding-inline: 80px; display: grid;
          grid-template-columns: 1fr 720px 1fr; place-items: center; white-space: nowrap;
          background: radial-gradient(ellipse at 45% 0%, #143a31, #0a241e 68%, #071812);
          color: #fbf8ea;
        }
        canvas { position: absolute; inset: 0; z-index: -1; opacity: .75; }
        .coin {
          width: 200px; height: 200px;
          mask: url("${embed('rwicon_white.svg', 'image/svg+xml')}") no-repeat center / contain;
          background: linear-gradient(145deg, #edb962 10%, #ffe6a3 44%, #e6ab4d 90%);
        }
        .brand {
          justify-self: stretch; text-align: center; border-inline: 2px solid #ffdc9160;
          font: 700 120px/84px Fraunces; letter-spacing: -.01em;
        }
        .pair { font: 600 72px/1 Plex; color: #a3e3ce; }
      </style>
      <canvas width="1600" height="320"></canvas>
      <div class="coin"></div>
      <div class="brand"><span>RialWatch</span></div>
      <div class="pair">USD/IRR</div>`);

    await page.evaluate(async () => {
      await document.fonts.ready;
      // Keep the entire name inside a centered 16:9 crop.
      const name = document.querySelector('.brand span').getBoundingClientRect();
      const inset = (innerWidth - innerHeight * 16 / 9) / 2;
      if (name.left < inset || name.right > innerWidth - inset) {
        throw new Error('RialWatch would be clipped in a landscape preview');
      }

      // Overlapping twelve-lobed curves form the banknote rosettes at either edge.
      const ctx = document.querySelector('canvas').getContext('2d');
      const halfPetal = Math.PI / 12;
      function rosette(radius, amplitude, lines, color, width, phase = 0) {
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        for (let k = 0; k < lines; k++) {
          const angle = phase + halfPetal * .53 * (2 * k / (lines - 1) - 1);
          for (let j = 0; j <= 720; j++) {
            const t = j * Math.PI / 360;
            const x = radius * Math.cos(t + angle) + amplitude * Math.cos(angle - 11 * t);
            const y = radius * Math.sin(t + angle) + amplitude * Math.sin(angle - 11 * t);
            if (j === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
      }
      for (const x of [-210, ctx.canvas.width + 210]) {
        ctx.setTransform(1, 0, 0, 1, x, ctx.canvas.height / 2);
        rosette(223, 58, 15, '#53c3a06d', 1.45);
        rosette(202, 32, 11, '#64dab84a', 1.3, halfPetal);
      }
    });
    await page.screenshot({ path: path.join(assets, 'rialwatch-banner.jpg'), quality: 93 });
  } finally {
    await browser.close();
  }
}

render().catch(error => { console.error(error); process.exitCode = 1; });
