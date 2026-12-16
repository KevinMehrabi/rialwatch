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
    const page = await browser.newPage({ viewport: { width: 1200, height: 600 } });
    await page.setContent(`<!doctype html>
      <style>
        @font-face { font-family: Fraunces; src: url("${embed('fonts/fraunces-latin.woff2', 'font/woff2')}"); font-weight: 600 700; }
        @font-face { font-family: Plex; src: url("${embed('fonts/ibm-plex-sans-latin.woff2', 'font/woff2')}"); font-weight: 400 700; }
        body {
          margin: 0; height: 100vh; display: grid; place-content: center; justify-items: center;
          background: radial-gradient(ellipse at 50% 15%, #143a31, #0a241e 50%, #071812);
          color: #fbf8ea;
        }
        canvas { position: absolute; inset: 0; z-index: -1; opacity: .82; }
        .coin {
          width: 190px; height: 190px; margin-bottom: 22px;
          mask: url("${embed('rwicon_white.svg', 'image/svg+xml')}") no-repeat center / contain;
          background: linear-gradient(145deg, #edb962 10%, #ffe6a3 44%, #e6ab4d 90%);
        }
        .brand { font: 700 124px/1.05 Fraunces; letter-spacing: -.8px; }
        .subtitle { font: 500 47px/1.25 Plex; letter-spacing: 1px; color: #a3e3ce; margin-top: 6px; }
      </style>
      <canvas width="1200" height="600"></canvas>
      <div class="coin"></div>
      <div class="brand">RialWatch</div>
      <div class="subtitle">Iranian Rial Benchmark</div>`);

    await page.evaluate(async () => {
      await document.fonts.ready;
      // Keep the lettering and coin inside the centered square some clients crop to.
      for (const item of document.querySelectorAll('div')) {
        const bounds = item.getBoundingClientRect();
        if (bounds.left < 320 || bounds.right > 880) throw new Error('Preview exceeds the safe area');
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
      for (const x of [0, 1200]) {
        ctx.setTransform(1, 0, 0, 1, x, 300);
        rosette(223, 58, 15, '#53c3a06d', 1.45);
        rosette(202, 32, 11, '#64dab84a', 1.3, halfPetal);
        rosette(145, 50, 10, '#64dab845', 1.3);
        rosette(128, 28, 10, '#edc37580', 1.3, halfPetal);
        rosette(76, 39, 10, '#52e3b664', 1.2);
        rosette(44, 25, 7, '#edc37575', 1.15, halfPetal);
      }
    });
    await page.screenshot({ path: path.join(assets, 'rialwatch-preview.jpg'), quality: 93 });
  } finally {
    await browser.close();
  }
}

render().catch(error => { console.error(error); process.exitCode = 1; });
