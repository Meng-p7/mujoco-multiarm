import { Matrix4, Quaternion, Vector3 } from 'three';

export const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
export const position = (array, id) => new Vector3().fromArray(array, 3 * id);

export function orientation(array, id) {
  const i = 9 * id;
  const mat = new Matrix4().set(
    array[i],
    array[i + 1],
    array[i + 2],
    0,
    array[i + 3],
    array[i + 4],
    array[i + 5],
    0,
    array[i + 6],
    array[i + 7],
    array[i + 8],
    0,
    0,
    0,
    0,
    1,
  );
  return new Quaternion().setFromRotationMatrix(mat);
}

// Solve (J Jᵀ + λ² I) x = residual. Positive damping makes this 3×3 or 6×6
// system positive definite, even at a singularity.
function solveDamped(j, residual, damping) {
  const n = j.length;
  const a = j.map((row, i) => j.map((col, k) => dot(row, col) + (i === k ? damping ** 2 : 0)));
  for (let k = 0; k < n; k++) {
    for (let i = k + 1; i < n; i++) {
      const factor = a[i][k] / a[k][k];
      for (let t = k + 1; t < n; t++) a[i][t] -= factor * a[k][t];
      residual[i] -= factor * residual[k];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let k = i + 1; k < n; k++) residual[i] -= a[i][k] * residual[k];
    residual[i] /= a[i][i];
  }
  return residual;
}

export class PinchIK {
  constructor(sim) {
    this.sim = sim;
    this.scratch = new sim.mj.MjData(sim.model);
    this.linear = new sim.mj.DoubleBuffer(3 * sim.model.nv);
    this.angular = new sim.mj.DoubleBuffer(3 * sim.model.nv);
  }

  solve(arm, target, desired, home, peg) {
    const { mj, model, data } = this.sim;
    const scratch = this.scratch;
    const qpos = scratch.qpos,
      ctrl = data.ctrl;
    qpos.set(data.qpos);
    arm.qpos.forEach((q, i) => {
      qpos[q] = ctrl[arm.motors[i]];
    });
    mj.mj_kinematics(model, scratch);
    mj.mj_comPos(model, scratch);
    mj.mj_jacSite(model, scratch, this.linear, this.angular, arm.siteId);
    const dp = target.clone().sub(position(scratch.site_xpos, arm.siteId));
    const error = dp.toArray();
    let angle = 0;
    if (desired) {
      const q = desired.clone().multiply(orientation(scratch.site_xmat, arm.siteId).invert());
      const sin = Math.hypot(q.x, q.y, q.z);
      angle = 2 * Math.atan2(sin, Math.abs(q.w));
      const gain = sin < 1e-9 ? 0 : ((q.w < 0 ? -0.5 : 0.5) * angle) / sin;
      error.push(q.x * gain, q.y * gain, q.z * gain);
    }
    const p = this.linear.GetView(),
      r = this.angular.GetView();
    const j = error.map((_, k) => arm.dofs.map((d) => (k < 3 ? p : r)[(k % 3) * model.nv + d]));
    const bias = arm.qpos.map((q, i) => (peg ? 0.05 : 0.02) * (home[i] - qpos[q]));
    const result = solveDamped(
      j,
      error.map((e, k) => e - dot(j[k], bias)),
      peg ? 0.05 : 0.03,
    );
    const dq = bias.map((b, i) => b + result.reduce((sum, x, k) => sum + j[k][i] * x, 0));
    return { dq, distance: dp.length(), angle };
  }

  dispose() {
    this.angular.delete();
    this.linear.delete();
    this.scratch.delete();
  }
}
