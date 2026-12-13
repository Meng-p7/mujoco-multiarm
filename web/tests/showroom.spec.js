import { test as base, expect } from '@playwright/test';

// Test the production files and user-visible controls, not a second physics loop or a mock.
const test = base.extend({
  showroom: async ({ page, baseURL }, use) => {
    const errors = [],
      wasm = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text());
    });
    page.on('request', (r) => {
      if (/^https?:/.test(r.url()) && !r.url().startsWith(baseURL))
        errors.push(`Outside Pages base: ${r.url()}`);
    });
    page.on('requestfailed', (r) => {
      if (r.failure()?.errorText !== 'net::ERR_ABORTED')
        errors.push(`${r.url()} ${r.failure()?.errorText}`);
    });
    page.on('response', (r) => {
      if (r.status() >= 400) errors.push(`${r.status()} ${r.url()}`);
      if (r.url().endsWith('.wasm')) wasm.push(r.headers()['content-type']);
    });
    await page.goto('./');
    await expect(page.locator('#status')).toHaveAttribute('data-state', 'ready');
    await use(page);
    expect(errors).toEqual([]);
    expect(wasm).toContain('application/wasm');
  },
});

test.beforeAll(async ({ browser }) => {
  if (process.env.SHOWROOM_GPU !== '1') return;
  const session = await browser.newBrowserCDPSession();
  const { gpu } = await session.send('SystemInfo.getInfo');
  await session.detach();
  const renderer = gpu.auxAttributes.glRenderer;
  console.log(`Hardware benchmark: ${browser.version()} · ${renderer}`);
  expect(renderer).toBeTruthy();
  expect(renderer).not.toMatch(/swiftshader|llvmpipe|software/i);
});

const exhibits = [
  ['piper-pick', 0.5, -0.15, 0.02],
  ['yam-peg', 0.38, 0, 0.053],
  ['franka-pick', 0.5, -0.15, 0.04],
  ['handoff', 0.38, -0.15, 0.02],
];
for (const [id, x, y, z] of exhibits) {
  test(`${id}: load, lift and reach the physical goal`, async ({ showroom: page }) => {
    await page.locator(`[data-id="${id}"]`).click();
    const status = page.locator('#status');
    await expect(status).toHaveAttribute('data-state', 'ready');
    await expect(page.locator('#fps')).toHaveText(/\d+ FPS/);
    await page.evaluate(() => {
      window.samples = [];
      const observe = () => {
        const label = document.querySelector('#status').textContent;
        const xyz = document
          .querySelector('#coords')
          .textContent.match(/-?\d+\.\d+/g)
          .map(Number);
        window.samples.push({
          label,
          xyz,
          fps: parseInt(document.querySelector('#fps').textContent),
        });
      };
      observe();
      new MutationObserver(observe).observe(document.querySelector('#coords'), { childList: true });
    });
    await page.locator('#run').click();
    await expect(status).toHaveAttribute('data-state', /^(success|failed|error)$/);
    await expect(status).toHaveAttribute('data-state', 'success');
    const samples = await page.evaluate(() => window.samples);
    const [endX, endY, endZ] = samples.at(-1).xyz;
    expect(Math.hypot(endX - x, endY - y)).toBeLessThan(0.035);
    expect(Math.abs(endZ - z)).toBeLessThan(0.02);
    expect(Math.max(...samples.map((p) => p.xyz[2])) - samples[0].xyz[2]).toBeGreaterThan(0.075);
    if (id === 'handoff') {
      const giver = samples.filter((p) => p.label.startsWith('YAM'));
      const receiver = samples.filter((p) => p.label.startsWith('PIPER'));
      for (const leg of [giver, receiver])
        expect(Math.max(...leg.map((p) => p.xyz[2]))).toBeGreaterThan(0.1);
      expect(Math.hypot(receiver[0].xyz[0] - 0.42, receiver[0].xyz[1] - 0.04)).toBeLessThan(0.08);
    }
    const fps = samples
      .slice(1)
      .map((s) => s.fps)
      .sort((a, b) => a - b);
    const median = fps[Math.floor(fps.length / 2)];
    console.log(`${id}: median ${median} FPS, final xyz = ${[endX, endY, endZ]}`);
    // Hosted CI uses software WebGL. Gate display cadence only on a real GPU.
    if (process.env.SHOWROOM_GPU === '1') expect(median).toBeGreaterThanOrEqual(57);
  });
}

test('table picking, camera drag, restart and scene switching', async ({ showroom: page }) => {
  const canvas = page.locator('canvas'),
    coords = page.locator('#coords'),
    status = page.locator('#status');
  const initial = await coords.textContent();
  const b = await canvas.boundingBox();
  const x = b.x + b.width * 0.65,
    y = b.y + b.height * 0.78;
  await page.evaluate(() => {
    Math.random = () => 0.7;
  });
  await page.mouse.click(x, y);
  await expect(status).toHaveText('方块已重新摆放');
  await expect(coords).not.toHaveText(initial);
  const placed = await coords.textContent(),
    first = await canvas.screenshot();
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x - 90, y - 20, { steps: 8 });
  await page.mouse.up();
  expect(await canvas.screenshot()).not.toEqual(first);
  await expect(coords).toHaveText(placed);
  await page.locator('#run').click();
  await expect(status).toHaveAttribute('data-state', 'success'); // Run from the new start.
  await page.locator('#reset').click();
  await expect(coords).toHaveText(initial);
  // Interrupt an active expert and an in-flight scene download.
  await page.locator('#run').click();
  await page.evaluate(() => {
    document.querySelector('[data-id="franka-pick"]').click();
    document.querySelector('[data-id="handoff"]').click();
  });
  await expect(status).toHaveAttribute('data-state', 'ready');
  await expect(page.locator('#title')).toHaveText('YAM + Piper 交接');
  await page.locator('[data-id="piper-pick"]').click();
  await expect(coords).toHaveText(initial);
});
