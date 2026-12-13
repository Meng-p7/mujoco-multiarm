import { Vector3 } from 'three';
import { clamp, orientation, position } from './ik.js';

const pickPhases = [
  '接近',
  '预抓取',
  '下降',
  '合爪',
  '抬起',
  '搬运',
  '放下',
  '松爪',
  '抬离方块',
  '让出交接区',
];
const pegPhases = ['悬停', '对准销杆', '合爪', '提销', '移至孔口', '插入'];
const above = (point, height) => point.clone().add(new Vector3(0, 0, height));

// Each control tick reads live MuJoCo state. This controller only writes ctrl;
// in particular the cube remains a free body throughout both halves of a handoff.
export class Expert {
  constructor(sim) {
    this.sim = sim;
    this.peg = sim.scene.task === 'peg_insert';
    this.beginArm(0);
  }

  beginArm(index) {
    const { data, arms } = this.sim;
    this.index = index;
    this.arm = arms[index];
    this.home = this.arm.qpos.map((q) => data.qpos[q]);
    this.desired = orientation(data.site_xmat, this.arm.siteId);
    this.origin = this.sim.objectPosition();
    this.peak = this.origin.z;
    this.giving = arms.length === 2 && index === 0;
    this.goal = this.giving ? position(data.xpos, this.sim.handoff) : this.sim.goalPosition();
    this.graspOffset = new Vector3();
    this.phase = this.ticks = this.stable = 0;
  }

  get label() {
    const name = this.arm.name.split('_').at(-1).toUpperCase();
    return `${name} · ${(this.peg ? pegPhases : pickPhases)[this.phase]}`;
  }

  pickTarget(rot) {
    const origin = this.origin,
      phase = this.phase;
    if (phase < 4) return above(origin, [0.18, 0.09, 0, 0][phase]);
    const offset = this.graspOffset.clone().applyQuaternion(rot);
    if (phase === 4) return above(origin, 0.18).sub(offset);
    if (phase === 9) return this.goal.clone().add(new Vector3(0, 0.24, 0.2));
    return above(this.goal, phase === 5 || phase === 8 ? 0.18 : 0).sub(offset);
  }

  pegTarget(actual) {
    if (this.phase < 4) return above(this.origin, [0.1, 0.03, 0.03, 0.12][this.phase]);
    if (this.phase === 4) return above(this.goal, 0.165);
    const tip = position(this.sim.data.site_xpos, this.sim.tip);
    const correction = above(this.goal, 0.002)
      .sub(tip)
      .multiplyScalar(0.5)
      .clampScalar(-0.003, 0.003);
    this.insert ??= new Vector3(this.goal.x, this.goal.y, actual.z);
    const delta = above(this.goal, 0.077).add(correction).sub(this.insert).clampLength(0, 0.0025);
    return this.insert.add(delta);
  }

  tick() {
    const sim = this.sim,
      { data, model, scene } = sim;
    const arm = this.arm,
      phase = this.phase;
    const actual = position(data.site_xpos, arm.siteId);
    const rot = orientation(data.site_xmat, arm.siteId);
    const target = this.peg ? this.pegTarget(actual) : this.pickTarget(rot);
    const { dq, distance, angle } = sim.ik.solve(
      arm,
      target,
      arm.positionOnly ? null : this.desired,
      this.home,
      this.peg,
    );
    const object = sim.objectPosition();
    this.peak = Math.max(this.peak, object.z);
    this.ticks++;
    const actualError = target.distanceTo(actual);
    const advance = this.peg
      ? this.advancePeg(distance, angle, actualError)
      : this.advancePick(distance, angle, actualError, actual, rot, object);
    if (sim.state !== 'running') return;
    if (advance) {
      this.phase++;
      this.ticks = this.stable = 0;
    }
    const slow = this.peg ? this.phase >= 3 : [2, 3, 6, 7].includes(this.phase);
    const gain = slow ? (this.peg ? 0.25 : 0.3) : 0.8;
    const ctrl = data.ctrl,
      scale = scene.actionScale;
    arm.motors.forEach((id, i) => {
      ctrl[id] = clamp(ctrl[id] + clamp(gain * dq[i], -scale, scale), ...arm.limits[i]);
    });
    const g = arm.grip,
      close = this.peg ? phase >= 2 : phase >= 3 && phase <= 6;
    const range = model.actuator_ctrlrange;
    ctrl[g.motor] = clamp(
      g.delta ? ctrl[g.motor] + (close ? -scale : scale) : close ? g.close : g.open,
      range[g.motor * 2],
      range[g.motor * 2 + 1],
    );
    // Stop at a stable release for the final arm. The giver first clears the cube
    // vertically, then moves sideways before the receiver senses its new position.
    if (!this.peg && this.phase === (this.giving ? 10 : 8)) this.finishPick(object);
    else if (this.ticks > 180) sim.finish(false, `${this.label}超时`);
  }

  advancePick(distance, angle, actualError, actual, rot, object) {
    if (this.phase === 3) {
      const grip = this.arm.grip,
        v = this.sim.data.qvel;
      const settled = grip.dofs.every((d) => Math.abs(v[d]) <= 0.5 * grip.stroke);
      this.stable = this.ticks >= 8 && settled ? this.stable + 1 : 0;
      if (this.stable < 3) return false;
      this.graspOffset.copy(object).sub(actual).applyQuaternion(rot.clone().invert());
      return true;
    }
    if (this.phase === 7) {
      const { data, model, joint } = this.sim;
      const speed = position(data.qvel.subarray(model.jnt_dofadr[joint]), 0).length();
      this.stable = speed < 0.03 ? this.stable + 1 : 0;
      return this.ticks >= 20 && this.stable >= 5;
    }
    if (this.phase >= 8) return distance < 0.012 && actualError < 0.04;
    if (this.phase === 2 || this.phase === 6) {
      this.stable = distance < 0.012 && actualError < 0.02 ? this.stable + 1 : 0;
      return this.stable >= 3;
    }
    return distance < 0.012 && angle < 0.15;
  }

  finishPick(object) {
    const lifted = this.peak - this.origin.z > 0.08;
    const marker = this.giving ? 'handoff_zone' : this.sim.scene.goal;
    const radius = this.sim.model.geom_size[3 * this.sim.id('GEOM', `${marker}_geom`)];
    const placed =
      Math.hypot(object.x - this.goal.x, object.y - this.goal.y) <= radius &&
      Math.abs(object.z - this.goal.z) < 0.02;
    if (!lifted || !placed) this.sim.finish(false, lifted ? '方块未落入目标区' : '未抓稳方块');
    else if (this.giving)
      this.beginArm(1); // Reacquire the cube after the giver has released it.
    else this.sim.finish(true, '方块已放入目标区');
  }

  advancePeg(distance, angle, actualError) {
    if (this.phase === 5) {
      const { data, tip, object } = this.sim;
      const d = position(data.site_xpos, tip).sub(this.goal);
      if (
        Math.abs(d.x) < 0.0055 &&
        Math.abs(d.y) < 0.0055 &&
        d.z > -0.004 &&
        d.z < 0.006 &&
        data.xmat[object * 9 + 8] > 0.92
      )
        this.sim.finish(true, '销尖已进入孔底');
      return false;
    }
    if (this.phase === 2) return this.ticks >= 25;
    const aligned = distance < 0.008 && angle < 0.15;
    if (this.phase !== 1) return aligned;
    this.stable = aligned && actualError < 0.012 ? this.stable + 1 : 0;
    return this.stable >= 3;
  }
}
