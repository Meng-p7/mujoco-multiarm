import loadMujoco from '@mujoco/mujoco';
import wasmURL from '@mujoco/mujoco/mujoco.wasm?url';
import { Simulation } from './simulation.js';

// Relative to the document, not the origin or Vite's hashed JS chunk.
const root = new URL('./scenes/', document.baseURI);
async function resource(path, signal) {
  const response = await fetch(new URL(path, root), { signal });
  if (!response.ok) throw new Error(`${path}：HTTP ${response.status}`);
  return response;
}

export async function openShowroom() {
  const [mj, scenes] = await Promise.all([
    loadMujoco({
      locateFile: (name, prefix) => (name.endsWith('.wasm') ? wasmURL : prefix + name),
    }),
    resource('manifest.json').then((r) => r.json()),
  ]);
  mj.FS.mkdir('/showroom');
  mj.FS.mkdir('/showroom/meshes');
  const staged = new Set();
  async function load(scene, signal) {
    await Promise.all(
      [scene.xml, ...scene.files].map(async (path) => {
        if (staged.has(path)) return;
        const bytes = await (await resource(path, signal)).arrayBuffer();
        signal.throwIfAborted();
        mj.FS.writeFile(`/showroom/${path}`, new Uint8Array(bytes));
        staged.add(path);
      }),
    );
    signal.throwIfAborted();
    const model = mj.MjModel.mj_loadXML(`/showroom/${scene.xml}`);
    try {
      return new Simulation(mj, model, scene);
    } catch (e) {
      model.delete();
      throw e;
    }
  }
  return { scenes, load, version: mj.mj_versionString() };
}
