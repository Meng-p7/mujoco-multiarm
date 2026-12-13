import { defineConfig } from '@playwright/test';

const url = 'http://127.0.0.1:4173/mujoco-multiarm/';
export default defineConfig({
  testDir: './tests',
  workers: 1,
  timeout: 60000,
  expect: { timeout: 20000 },
  use: {
    baseURL: url,
    channel: process.env.SHOWROOM_GPU === '1' ? 'chromium' : undefined,
    viewport: { width: 1080, height: 768 },
    screenshot: 'only-on-failure',
    launchOptions: {
      executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
      args:
        process.env.SHOWROOM_GPU === '1'
          ? ['--enable-gpu', '--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist']
          : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
    },
  },
  webServer: {
    command:
      'npm run preview -- --host 127.0.0.1 --port 4173 --strictPort --base=/mujoco-multiarm/',
    url,
    reuseExistingServer: false,
  },
});
