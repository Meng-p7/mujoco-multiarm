import { Expert } from './expert.js';
import { PinchIK, position } from './ik.js';

export class Simulation {
  constructor(mj, model, scene) {
    this.mj = mj;
    this.model = model;
    this.scene = scene;
    const options = model.opt;
    this.dt = options.timestep;
    options.delete();
    this.home = this.id('KEY', 'showroom_home');
    this.table = this.id('GEOM', 'workbench_top');
    this.object = this.id('BODY', scene.object);
    this.joint = this.id('JOINT', `${scene.object}_freejoint`);
    const peg = scene.task === 'peg_insert';
    this.goal = this.id(peg ? 'SITE' : 'BODY', scene.goal);
    this.tip = peg ? this.id('SITE', 'peg_tip') : null;
    this.handoff = scene.task === 'handoff' ? this.id('BODY', 'handoff_zone') : null;
    this.arms = scene.arms.map((arm) => ({ ...arm, siteId: this.id('SITE', arm.site) }));
    this.data = new mj.MjData(model);
    this.ik = new PinchIK(this);
    this.reset();
  }

  id(type, name) {
    const id = this.mj.mj_name2id(this.model, this.mj.mjtObj[`mjOBJ_${type}`].value, name);
    if (id < 0) throw new Error(`场景缺少 ${type}: ${name}`);
    return id;
  }

  objectPosition() {
    return position(this.data.xpos, this.object);
  }
  goalPosition() {
    return position(this.tip === null ? this.data.xpos : this.data.site_xpos, this.goal);
  }

  reset(spawn = null) {
    const { mj, model, data } = this;
    mj.mj_resetDataKeyframe(model, data, this.home);
    this.spawn = spawn;
    if (spawn) {
      const q = model.jnt_qposadr[this.joint],
        v = model.jnt_dofadr[this.joint];
      data.qpos.set(spawn, q); // Only reset-time placement; never move an object during a grasp.
      data.qvel.fill(0, v, v + 6);
    }
    mj.mj_forward(model, data);
    this.steps = 0;
    this.expert = null;
    this.state = 'ready';
    this.message = '就绪';
  }

  scatter() {
    this.reset();
    const p = this.objectPosition();
    // Keep random starts inside the active arm's reachable patch of the bench.
    const radius = this.scene.id === 'piper-pick' ? 0.055 : 0.02;
    this.reset([p.x + (2 * Math.random() - 1) * radius, p.y + (2 * Math.random() - 1) * radius]);
    this.message = this.tip === null ? '方块已重新摆放' : '销杆已重新摆放';
  }

  start() {
    this.reset(this.spawn);
    this.expert = new Expert(this);
    this.state = 'running';
  }

  finish(ok, message) {
    this.state = ok ? 'success' : 'failed';
    this.message = message;
  }

  step() {
    if (this.state === 'running' && this.steps % this.scene.frameSkip === 0) this.expert.tick();
    this.mj.mj_step(this.model, this.data);
    this.steps++;
  }

  dispose() {
    this.ik.dispose();
    this.data.delete();
    this.model.delete();
  }
}
