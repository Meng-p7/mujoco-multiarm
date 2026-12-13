import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

function shape(m, id) {
  const [x, y, z] = m.geom_size.subarray(3 * id, 3 * id + 3);
  switch (m.geom_type[id]) {
    case 0:
      return new T.PlaneGeometry(2 * x, 2 * y);
    case 2:
      return new T.SphereGeometry(x, 16, 12);
    case 3:
      return new T.CapsuleGeometry(x, 2 * y, 6, 12).rotateX(Math.PI / 2);
    case 4:
      return new T.SphereGeometry(1, 16, 12).scale(x, y, z);
    case 5:
      return new T.CylinderGeometry(x, x, 2 * y, 32).rotateX(Math.PI / 2);
    case 6:
      return new T.BoxGeometry(2 * x, 2 * y, 2 * z);
    case 7: {
      const mesh = m.geom_dataid[id],
        v = 3 * m.mesh_vertadr[mesh],
        f = 3 * m.mesh_faceadr[mesh];
      const geometry = new T.BufferGeometry();
      geometry.setAttribute(
        'position',
        new T.BufferAttribute(m.mesh_vert.slice(v, v + 3 * m.mesh_vertnum[mesh]), 3),
      );
      const faces = m.mesh_face.subarray(f, f + 3 * m.mesh_facenum[mesh]);
      geometry.setIndex(new T.BufferAttribute(new Uint32Array(faces), 1));
      geometry.computeVertexNormals();
      return geometry;
    }
    default:
      throw new Error(`不支持的可视几何体：${m.geom_type[id]}`);
  }
}

function pose(node, pos, quat, i) {
  node.position.fromArray(pos, 3 * i);
  const q = 4 * i; // MuJoCo stores wxyz; Three stores xyzw.
  node.quaternion.set(quat[q + 1], quat[q + 2], quat[q + 3], quat[q]);
}

export class Viewport {
  constructor(canvas, onTableClick) {
    this.renderer = new T.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = T.PCFShadowMap;
    this.scene = new T.Scene();
    this.scene.background = new T.Color(0xd7e4e3);
    this.scene.fog = new T.FogExp2(0xd7e4e3, 0.18);
    const grid = new T.GridHelper(6, 60, 0x789193, 0x90a6a5);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -0.0395;
    this.scene.add(grid);
    this.camera = new T.PerspectiveCamera(36, 1, 0.015, 12);
    this.camera.up.set(0, 0, 1); // Render in MuJoCo coordinates, no axis swaps in picking or IK.
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, {
      enableDamping: true,
      enablePan: false,
      minDistance: 0.5,
      maxDistance: 2.8,
      maxPolarAngle: Math.PI * 0.47,
    });
    const sky = new T.HemisphereLight(0xf2ffff, 0xa4b6bf, 2.1);
    sky.position.set(0, 0, 1);
    const key = new T.DirectionalLight(0xfff7eb, 2.1);
    key.position.set(1.6, -1.2, 2.8);
    key.castShadow = true;
    Object.assign(key.shadow.camera, {
      left: -1.15,
      right: 1.15,
      top: 1.15,
      bottom: -1.15,
      near: 0.1,
      far: 5,
    });
    key.shadow.normalBias = 0.001;
    key.shadow.mapSize.set(512, 512);
    this.scene.add(sky, key);
    this.bindPicking(canvas, onTableClick);
    new ResizeObserver(() => {
      const { width, height } = canvas.getBoundingClientRect();
      this.renderer.setSize(width, height, false);
      this.camera.aspect = width / Math.max(height, 1);
      this.camera.updateProjectionMatrix();
    }).observe(canvas);
  }

  bindPicking(canvas, onClick) {
    let down;
    canvas.addEventListener('pointerdown', (e) => {
      down = e.isPrimary && e.button === 0 ? [e.clientX, e.clientY] : null;
    });
    canvas.addEventListener('pointermove', (e) => {
      if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) down = null;
    });
    canvas.addEventListener('pointercancel', () => {
      down = null;
    });
    canvas.addEventListener('pointerup', (e) => {
      if (!down || !this.table) return;
      down = null;
      const b = canvas.getBoundingClientRect(),
        ray = new T.Raycaster();
      ray.setFromCamera(
        {
          x: (2 * (e.clientX - b.left)) / b.width - 1,
          y: 1 - (2 * (e.clientY - b.top)) / b.height,
        },
        this.camera,
      );
      const hit = ray.intersectObject(this.root, true)[0];
      if (hit?.object === this.table && hit.face.normal.z > 0.9) onClick();
    });
  }

  mount(sim) {
    const m = sim.model;
    this.root = new T.Group();
    this.bodies = new Map();
    const parts = new Map(),
      local = new T.Object3D();
    const pos = m.geom_pos,
      quat = m.geom_quat;
    for (let g = 0; g < m.ngeom; g++) {
      if (m.geom_group[g] >= 3) continue; // Do not draw collision proxies on top of the CAD.
      const mat = m.geom_matid[g];
      const rgba = mat < 0 ? m.geom_rgba.subarray(4 * g) : m.mat_rgba.subarray(4 * mat);
      if (rgba[3] === 0) continue;
      const color = new T.Color().setRGB(rgba[0], rgba[1], rgba[2], T.SRGBColorSpace);
      const body = m.geom_bodyid[g];
      if (!this.bodies.has(body)) {
        const group = new T.Group();
        this.bodies.set(body, group);
        this.root.add(group);
      }
      const geo = shape(m, g);
      pose(local, pos, quat, g);
      if (m.geom_type[g] === 7) {
        // One draw call per link rather than per CAD part (up to 32 on one Piper link).
        local.updateMatrix();
        geo.applyMatrix4(local.matrix);
        const colors = new Float32Array(geo.attributes.position.count * 3);
        for (let i = 0; i < colors.length; i += 3) color.toArray(colors, i);
        geo.setAttribute('color', new T.BufferAttribute(colors, 3));
        if (!parts.has(body)) parts.set(body, []);
        parts.get(body).push(geo);
      } else {
        if (m.geom_type[g] === 0) color.set(0x9cacab);
        if (g === sim.table) color.set(0xe5e9e4);
        if (rgba[3] < 1) color.set(body === sim.handoff ? 0xd28a28 : 0x008578);
        const node = new T.Mesh(
          geo,
          new T.MeshLambertMaterial({
            color,
            transparent: rgba[3] < 1,
            opacity: rgba[3] < 1 ? 0.55 : 1,
            depthWrite: rgba[3] >= 1,
          }),
        );
        pose(node, pos, quat, g);
        node.castShadow = body !== 0 && rgba[3] >= 1;
        node.receiveShadow = true;
        this.bodies.get(body).add(node);
        if (g === sim.table) this.table = node;
      }
    }
    const surface = new T.MeshLambertMaterial({ vertexColors: true });
    for (const [id, geos] of parts) {
      const node = new T.Mesh(mergeGeometries(geos), surface);
      node.castShadow = true;
      this.bodies.get(id).add(node);
      geos.forEach((g) => g.dispose());
    }
    this.scene.add(this.root);
    const handoff = sim.handoff !== null,
      franka = sim.scene.id === 'franka-pick';
    this.controls.target.set(0.27, handoff ? 0.12 : franka ? -0.1 : 0, franka ? 0.26 : 0.16);
    this.camera.position
      .copy(this.controls.target)
      .add(new T.Vector3(handoff ? 1.24 : 0.94, -0.68, 0.65));
    this.controls.update();
    this.draw(sim);
  }

  draw(sim) {
    const xyz = sim.data.xpos,
      quat = sim.data.xquat;
    for (const [i, group] of this.bodies) pose(group, xyz, quat, i);
    // Camera motion does not invalidate a directional light's shadow map.
    const now = performance.now();
    if (now - (this.lastShadow ?? -Infinity) >= 32 || this.lastSim !== sim || sim.steps === 0) {
      this.renderer.shadowMap.needsUpdate = true;
      this.lastShadow = now;
      this.lastSim = sim;
    }
    this.renderer.shadowMap.autoUpdate = false;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  clear() {
    if (!this.root) return;
    this.scene.remove(this.root);
    const materials = new Set();
    this.root.traverse((o) => {
      o.geometry?.dispose();
      if (o.material) materials.add(o.material);
    });
    materials.forEach((m) => m.dispose());
    this.root = this.table = this.bodies = this.lastSim = null;
  }
}
