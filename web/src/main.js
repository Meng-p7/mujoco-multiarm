import './style.css';
import { openShowroom } from './load.js';
import { Viewport } from './viewport.js';

const $ = (id) => document.getElementById(id);
const buttons = ['run', 'reset', 'scatter'].map($);
const descriptions = {
  pick_place: '把方块摆在不同起点，观察夹爪如何合拢、抬起并放到绿色目标区。',
  peg_insert: '夹住销杆，竖直提起，再根据销尖与孔底的误差缓慢插入。',
  handoff: 'YAM 先把方块放到琥珀色交接区并退开；Piper 重新定位，再送到绿色目标区。',
};
let view,
  showroom,
  sim,
  pending,
  previous = 0,
  debt = 0,
  since = 0,
  frames = 0,
  lastReadout = 0;

function reportError(error) {
  $('overlay').hidden = false;
  $('overlay').textContent = `加载或仿真失败：${error.message || error}`;
  $('status').textContent = '无法运行';
  $('status').dataset.state = 'error';
  buttons.forEach((b) => {
    b.disabled = true;
  });
  console.error(error);
}

function refresh() {
  $('status').dataset.state = sim.state;
  const message = sim.state === 'running' ? sim.expert.label : sim.message;
  if ($('status').textContent !== message) $('status').textContent = message;
  $('time').textContent = `${sim.data.time.toFixed(2)} s`;
  const { x, y, z } = sim.objectPosition();
  $('coords').textContent = `X ${x.toFixed(3)}　Y ${y.toFixed(3)}　Z ${z.toFixed(3)}`;
  $('run').disabled = sim.state === 'running';
}

function scatter() {
  if (sim) {
    sim.scatter();
    refresh();
  }
}
$('scatter').onclick = scatter;
$('run').onclick = () => {
  sim.start();
  refresh();
};
$('reset').onclick = () => {
  sim.reset();
  refresh();
};

async function select(scene) {
  pending?.abort();
  const request = (pending = new AbortController());
  view.clear();
  sim?.dispose();
  sim = null;
  buttons.forEach((b) => {
    b.disabled = true;
  });
  for (const b of $('scenes').children)
    b.setAttribute('aria-pressed', String(b.dataset.id === scene.id));
  $('title').textContent = scene.label;
  $('description').textContent = descriptions[scene.task];
  $('status').dataset.state = 'loading';
  $('status').textContent = '加载中';
  $('time').textContent = $('fps').textContent = $('coords').textContent = '—';
  $('overlay').hidden = false;
  $('overlay').textContent = `正在加载 ${scene.label}…`;
  try {
    sim = await showroom.load(scene, request.signal);
    view.mount(sim);
    $('overlay').hidden = true;
    buttons.forEach((b) => {
      b.disabled = false;
    });
    previous = since = performance.now();
    debt = frames = 0;
    refresh();
  } catch (e) {
    if (!request.signal.aborted) {
      view.clear();
      sim?.dispose();
      sim = null;
      reportError(e);
    }
  }
}

function frame(now) {
  if (sim && !document.hidden) {
    try {
      // Decouple a fixed 2 ms physics step and 50 Hz controller from display refresh.
      // Drop excess wall time after stalls instead of doing an unbounded catch-up.
      debt += Math.max(0, Math.min((now - previous) / 1000, 0.05));
      while (debt >= sim.dt) {
        sim.step();
        debt -= sim.dt;
      }
      view.draw(sim);
      frames++;
      if (now - since >= 1000) {
        $('fps').textContent = `${Math.round((1000 * frames) / (now - since))} FPS`;
        since = now;
        frames = 0;
      }
      if (now - lastReadout >= 75) {
        refresh();
        lastReadout = now;
      }
    } catch (e) {
      sim.dispose();
      sim = null;
      view.clear();
      reportError(e);
    }
  }
  previous = now;
  requestAnimationFrame(frame);
}

async function main() {
  view = new Viewport($('canvas'), scatter);
  showroom = await openShowroom();
  $('engine').textContent = `MuJoCo ${showroom.version} WASM × Three.js`;
  showroom.scenes.forEach((s, i) => {
    const b = document.createElement('button'),
      n = document.createElement('span');
    b.className = 'scene-choice';
    b.dataset.id = s.id;
    n.textContent = `0${i + 1}`;
    n.setAttribute('aria-hidden', 'true');
    b.append(n, s.label);
    b.onclick = () => select(s);
    $('scenes').append(b);
  });
  requestAnimationFrame(frame);
  await select(showroom.scenes[0]);
}
main().catch(reportError);
