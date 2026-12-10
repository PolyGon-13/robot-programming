import argparse
import json
import math
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
REPO = os.path.dirname(SIM)
sys.path.insert(0, SIM)
sys.path.insert(0, os.path.join(REPO, "src", "visual_servo", "visual_servo"))

import importlib.util

import servo_core as sc

_spec = importlib.util.spec_from_file_location("measured", os.path.join(SIM, "twolink_rl", "measured.py"))
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)
from deploy.obs_builder import ObservationBuilder, e_psi_from_quat
from deploy.policy_np import NumpyPolicy

CONTROL_DT = 0.1
TICK_DT = 1.0 / ms.CAMERA_RATE
TICKS_PER_CONTROL = int(round(CONTROL_DT / TICK_DT))
IK_TICKS = int(round(1.0 / (sc.VisualServo.CONTROL_RATE * TICK_DT)))
MARKER_HALF = 0.03
V_MAX_JOINT = 2.0
D_GOAL = sc.D_GOAL
START_Q = np.array([0.0, math.pi / 2])
TAN_H = ms.TAN_H
TAN_V = ms.TAN_V
MOUNT = sc.mount_transform(**ms.MOUNT)
Q_MIN = np.array(ms.Q_MIN)
Q_MAX = np.array(ms.Q_MAX)
RL_HOLD_AFTER = 0.0
RL_ACTION_EMA = 0.0
SCENARIOS = ("static", "lateral", "depth", "step", "wander", "near", "far", "edge", "edge_right", "jitter", "orbit", "waypoints")


def rot_to_quat_xyzw(r):
    w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return np.array([x, y, z, w])


def marker_rotation(normal_yaw):
    n = np.array([math.cos(normal_yaw), math.sin(normal_yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return np.stack((np.cross(up, n), up, n), axis=1)


class MarkerPath:
    def __init__(self, scenario, cam_pos, cam_rot, rng):
        self.s = scenario
        fwd = cam_rot[:, 2].copy()
        fwd[2] = 0.0
        fwd /= np.linalg.norm(fwd)
        self.fwd = fwd
        self.lat = np.array([-fwd[1], fwd[0], 0.0])
        self.p0 = cam_pos + D_GOAL * fwd
        self.yaw0 = math.atan2(-fwd[1], -fwd[0])
        self.rng = rng
        if scenario == "orbit":
            self.r0 = math.hypot(self.p0[0], self.p0[1])
            self.b0 = math.atan2(self.p0[1], self.p0[0])
            self.dir = 1.0 if rng.random() < 0.5 else -1.0
        if scenario == "waypoints":
            self.mount = MOUNT
            self.base, self.yaw = self.p0.copy(), self.yaw0
            self.hold = rng.uniform(0.0, 2.0)
            self._new_waypoint()
            self.jit_amp = rng.uniform(0.0, 0.02) if rng.random() < 0.5 else 0.0
            self.jit_f = rng.uniform(0.4, 1.5)
            self.jit_ph = rng.uniform(0, 2 * math.pi)
            jd = rng.normal(size=3)
            jd[2] *= 0.3
            self.jit_dir = jd / np.linalg.norm(jd)
            self.t_last = 0.0
        if scenario == "wander":
            self.amp = rng.uniform([0.03, 0.03, 0.0], [0.10, 0.08, math.radians(20)])
            self.freq = rng.uniform(0.03, 0.2, 3)
            self.phase = rng.uniform(0, 2 * math.pi, 3)

    def _new_waypoint(self):
        mid, half = (Q_MAX + Q_MIN) / 2, (Q_MAX - Q_MIN) / 2 * 0.95
        q = self.rng.uniform(mid - half, mid + half)
        tf = sc.camera_transform(q, self.mount)
        cp, cz, cx = tf[:3, 3], tf[:3, 2], tf[:3, 0]
        dist = self.rng.uniform(0.15, 0.65)
        lat = self.rng.uniform(-0.6, 0.6) * TAN_H * dist
        wp = cp + dist * cz + lat * cx
        wp[2] = cp[2] + self.rng.uniform(-0.04, 0.04)
        self.wp = wp
        self.wp_yaw = math.atan2(cz[1], cz[0]) + math.pi + self.rng.uniform(-math.radians(35), math.radians(35))
        self.speed = self.rng.uniform(0.02, 0.15)

    def _advance(self, t):
        dt = t - self.t_last
        self.t_last = t
        if self.hold > 0:
            self.hold = max(0.0, self.hold - dt)
            return
        delta = self.wp - self.base
        dist = np.linalg.norm(delta)
        step = min(self.speed * dt, dist)
        frac = step / max(dist, 1e-6)
        self.base = self.base + frac * delta
        dyaw = math.atan2(math.sin(self.wp_yaw - self.yaw), math.cos(self.wp_yaw - self.yaw))
        self.yaw += frac * dyaw
        if dist - step < 1e-4:
            self._new_waypoint()
            if self.rng.random() < 0.5:
                self.hold = self.rng.uniform(0.0, 3.0)

    def at(self, t):
        p, yaw = self.p0.copy(), self.yaw0
        if self.s == "lateral":
            p += 0.06 * math.sin(2 * math.pi * 0.15 * t) * self.lat
        elif self.s == "depth":
            p += 0.06 * math.sin(2 * math.pi * 0.10 * t) * self.fwd
        elif self.s == "step":
            p += (0.06 if 5.0 <= t < 12.0 else 0.0) * self.lat
        elif self.s in ("near", "far"):
            target = 0.12 if self.s == "near" else 0.50
            ramp = min(t / 5.0, 1.0) if t < 12.0 else max(1.0 - (t - 12.0) / 5.0, 0.0)
            p += (target - D_GOAL) * ramp * self.fwd
        elif self.s in ("edge", "edge_right"):
            p += (1.0 if self.s == "edge" else -1.0) * min(0.02 * t, 0.40) * self.lat
        elif self.s == "jitter":
            p += (0.015 * math.sin(2 * math.pi * 0.7 * t) + 0.005 * math.sin(2 * math.pi * 1.3 * t + 1.0)) * self.fwd
            p += 0.005 * math.sin(2 * math.pi * 0.9 * t + 2.0) * self.lat
        elif self.s == "orbit":
            b = self.b0 + self.dir * 0.15 * t
            p = np.array([self.r0 * math.cos(b), self.r0 * math.sin(b), self.p0[2]])
            yaw = b + math.pi
        elif self.s == "waypoints":
            self._advance(t)
            p = self.base + self.jit_amp * math.sin(2 * math.pi * self.jit_f * t + self.jit_ph) * self.jit_dir
            r = math.hypot(p[0], p[1])
            if r < 0.15:
                p[:2] *= 0.15 / max(r, 1e-6)
            yaw = self.yaw
        elif self.s == "wander":
            o = self.amp * np.sin(2 * math.pi * self.freq * t + self.phase) - self.amp * np.sin(self.phase)
            p += o[0] * self.lat + o[1] * self.fwd
            yaw += o[2]
        return p, marker_rotation(yaw)


class Actuator:
    def __init__(self, rng, ideal, stiction):
        self.ideal = ideal
        self.delay = 0.0 if ideal else rng.uniform(*ms.CMD_DELAY_RANGE)
        self.tau = rng.uniform(*ms.LAG_TAU_RANGE, 2)
        self.v_max = rng.uniform(*ms.JOINT_V_MAX_RANGE)
        self.deadband = np.array([rng.uniform(0.003, 0.005), rng.uniform(0.0, 0.005)])
        self.stick_prob = rng.uniform(*ms.STICK_PROB_RANGE) if stiction else 0.0
        self.rng = rng

    def reset(self, q):
        self.pending = []
        self.ref = np.array(q, dtype=float)
        self.applied = np.array(q, dtype=float)
        self.stick_until = 0.0
        self.next_stick_check = 0.0

    def command(self, q_cmd, t):
        q_cmd = np.array(q_cmd, dtype=float)
        self.pending.append((t + self.delay, q_cmd))
        if t >= self.next_stick_check:
            self.next_stick_check = t + CONTROL_DT
            moving2 = abs(q_cmd[1] - self.ref[1]) > self.deadband[1]
            if t >= self.stick_until and moving2 and self.rng.random() < self.stick_prob:
                self.stick_until = t + CONTROL_DT * int(self.rng.integers(2, 9))

    def physics(self, dt, t):
        while self.pending and self.pending[0][0] <= t + 1e-12:
            self.applied = self.pending.pop(0)[1]
        if self.ideal:
            return self.applied
        err = self.applied - self.ref
        move = np.abs(err) > self.deadband
        if t < self.stick_until:
            move[1] = False
        step = np.clip(np.minimum(dt / self.tau, 1.0) * err, -self.v_max * dt, self.v_max * dt)
        self.ref = self.ref + np.where(move, step, 0.0)
        return self.ref


class StateReporter:
    def __init__(self, rng, noise, q0):
        self.rng = rng
        self.noise = noise
        self.period = 1.0 / ms.STATE_RATE
        self.latency = rng.uniform(*ms.STATE_LATENCY_RANGE)
        self.next_t = rng.uniform(0.0, self.period)
        self.hist_t = [0.0]
        self.hist_q = [np.array(q0, dtype=float)]
        self.value = np.array(q0, dtype=float)

    def record(self, t, q):
        self.hist_t.append(t)
        self.hist_q.append(np.array(q, dtype=float))
        if len(self.hist_t) > 120:
            del self.hist_t[:-120], self.hist_q[:-120]

    def poll(self, t):
        while self.next_t <= t + 1e-9:
            ts = self.next_t - self.latency
            hq = np.array(self.hist_q)
            q = np.array([np.interp(ts, self.hist_t, hq[:, i]) for i in range(2)])
            if self.noise:
                q = np.round((q + self.rng.normal(0, 0.001, 2)) / (2 * math.pi / 16384)) * (2 * math.pi / 16384)
            self.value = q
            self.next_t += self.period


class Sensor:
    def __init__(self, rng, noise):
        self.rng = rng
        self.noise = noise
        self.latency = rng.uniform(*ms.CAMERA_LATENCY_RANGE)
        self.z_bias = rng.uniform(*ms.Z_BIAS_RANGE) if noise else 1.0
        self.psi_gain = rng.uniform(0.6, 1.0) if noise else 1.0
        self.psi_sigma = rng.uniform(math.radians(1), math.radians(5)) if noise else 0.0
        self.dropout = rng.uniform(0.0, 0.03) if noise else 0.0

    def measure(self, p_true, r_true, visible):
        if not visible or self.rng.random() < self.dropout:
            return None
        p = p_true.copy()
        if self.noise:
            p += self.rng.normal(0, ms.POS_NOISE, 3)
            p[2] = p_true[2] * self.z_bias + self.rng.normal(0, ms.Z_NOISE_FRAC * p_true[2])
        n = r_true[:, 2]
        psi_true = math.atan2(n[0], -n[2])
        psi = psi_true * self.psi_gain + self.rng.normal(0, self.psi_sigma) if self.noise else psi_true
        if self.noise and abs(psi_true) < math.radians(8) and self.rng.random() < 0.5:
            psi = -psi
        return (p, psi, rot_to_quat_xyzw(r_true))


def visible(p, r):
    z = p[2]
    if not (0.08 < z < 1.5):
        return False
    if abs(p[0]) + MARKER_HALF >= z * TAN_H or abs(p[1]) + MARKER_HALF >= z * TAN_V:
        return False
    return -r[2, 2] > math.cos(math.radians(70))


def make_controller(name, policy_path, q0, ik_kwargs=None):
    if name == "rl":
        pol = NumpyPolicy(policy_path)
        ob = ObservationBuilder(q0, d_goal=pol.d_goal, q_min=np.maximum(pol.q_min, Q_MIN),
                                q_max=np.minimum(pol.q_max, Q_MAX), max_dq=pol.max_dq,
                                history=pol.obs_history)

        hold_steps = int(round(RL_HOLD_AFTER / CONTROL_DT)) if RL_HOLD_AFTER > 0 else 0
        filt = {"a": np.zeros(2)}

        def step(meas, q_meas):
            p, psi = (meas[0], meas[1]) if meas is not None else (None, 0.0)
            obs = ob.observe(p, psi, q_meas)
            if hold_steps and p is None and ob.steps_unseen >= hold_steps:
                filt["a"] = np.zeros(2)
                return ob.q_cmd.copy()
            filt["a"] = RL_ACTION_EMA * filt["a"] + (1.0 - RL_ACTION_EMA) * pol.act(obs)
            return ob.apply(filt["a"])

        return TICKS_PER_CONTROL, step
    if name == "ik":
        kw = dict(ik_kwargs or {})
        kw.setdefault("mount", MOUNT)
        vs = sc.VisualServo(**kw)
        vs.reset(q0)
        dt = IK_TICKS * TICK_DT

        def step(meas, q_meas):
            if meas is None:
                return vs.step(None, q_meas, dt=dt)[0]
            return vs.step(meas[0], q_meas, meas[2], dt=dt)[0]

        return IK_TICKS, step
    hold = np.array(q0, dtype=float)
    return TICKS_PER_CONTROL, lambda meas, q_meas: hold.copy()


class Recorder:
    def __init__(self, m, path, width=640, height=480):
        import subprocess

        self.renderer = mujoco.Renderer(m, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0.1, 0.0, 0.15)
        self.cam.distance = 1.0
        self.cam.azimuth = -135
        self.cam.elevation = -35
        self.w, self.h = width, height
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * width}x{height}",
             "-r", str(round(1.0 / TICK_DT)), "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", path],
            stdin=subprocess.PIPE)

    def frame(self, d):
        self.renderer.update_scene(d, camera=self.cam)
        left = self.renderer.render().copy()
        self.renderer.update_scene(d, camera="color")
        right = self.renderer.render()
        self.proc.stdin.write(np.concatenate((left, right), axis=1).tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.renderer.close()


def run_episode(model_path, controller, scenario, seed, args, viewer=None, md=None, recorder=None):
    m, d = md if md is not None else (mujoco.MjModel.from_xml_path(model_path), None)
    d = d if d is not None else mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    d.qpos[:] = START_Q
    d.ctrl[:] = START_Q
    mujoco.mj_forward(m, d)
    site = m.site("color_optical").id
    mk = m.body("marker").mocapid[0]
    path = MarkerPath(scenario, d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy(), rng)
    act = Actuator(rng, args.ideal_actuator, not args.no_stiction)
    act.reset(START_Q)
    sens = Sensor(rng, not args.no_noise)
    reporter = StateReporter(rng, not args.no_noise, START_Q)
    ik_kwargs = json.loads(args.ik_args) if args.ik_args else {}
    period, ctrl = make_controller(controller, args.policy, START_Q, ik_kwargs)
    n_sub = int(round(TICK_DT / m.opt.timestep))
    ticks = int(round(args.duration / TICK_DT))
    log = {k: [] for k in ("t", "vis", "e_theta", "e_d", "e_psi", "q1", "q2", "q1_cmd", "q2_cmd", "marker_dist")}
    pending = []
    fresh = None
    for k in range(ticks):
        t0 = time.time()
        t = k * TICK_DT
        mp, mr = path.at(t)
        d.mocap_pos[mk] = mp
        w, x, y, z = rot_to_quat_xyzw(mr)[[3, 0, 1, 2]]
        d.mocap_quat[mk] = (w, x, y, z)
        mujoco.mj_forward(m, d)
        cp, cr = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
        p_true = cr.T @ (mp - cp)
        r_true = cr.T @ mr
        vis = visible(p_true, r_true)
        meas = sens.measure(p_true, r_true, vis)
        if meas is not None:
            pending.append((t + sens.latency, meas))
        while pending and pending[0][0] <= t + 1e-9:
            fresh = pending.pop(0)[1]
        reporter.poll(t)
        if k % period == 0:
            act.command(ctrl(fresh, reporter.value.copy()), t)
            fresh = None
        for i in range(n_sub):
            d.qpos[:2] = act.physics(m.opt.timestep, t + i * m.opt.timestep)
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        reporter.record(t + TICK_DT, d.qpos[:2])
        if k % TICKS_PER_CONTROL == 0:
            n = r_true[:, 2]
            log["t"].append(t)
            log["vis"].append(float(vis))
            log["e_theta"].append(math.degrees(math.atan2(p_true[0], p_true[2])))
            log["e_d"].append(1000 * (p_true[2] - D_GOAL))
            log["e_psi"].append(math.degrees(math.atan2(n[0], -n[2])))
            log["q1"].append(float(d.qpos[0]))
            log["q2"].append(float(d.qpos[1]))
            log["marker_dist"].append(float(np.linalg.norm(p_true)))
            log["q1_cmd"].append(float(act.applied[0]))
            log["q2_cmd"].append(float(act.applied[1]))
        if recorder is not None:
            recorder.frame(d)
        if viewer is not None:
            viewer.sync()
            if not viewer.is_running():
                break
            time.sleep(max(0.0, TICK_DT - (time.time() - t0)))
    return {k: np.array(v) for k, v in log.items()}


def summarize(log):
    vis = log["vis"] > 0.5
    late = log["t"] >= log["t"][-1] / 2
    dq = np.abs(np.diff(np.stack((log["q1_cmd"], log["q2_cmd"])), axis=1)).sum(0)

    def mean_abs(key, mask):
        return float(np.abs(log[key][mask]).mean()) if mask.any() else float("nan")

    def rms(key, mask):
        return float(np.sqrt(np.square(log[key][mask]).mean())) if mask.any() else float("nan")

    return {
        "visible_frac": float(vis.mean()),
        "abs_e_theta_deg": mean_abs("e_theta", vis),
        "rms_e_theta_deg": rms("e_theta", vis),
        "abs_e_d_mm": mean_abs("e_d", vis),
        "rms_e_d_mm": rms("e_d", vis),
        "abs_e_psi_deg": mean_abs("e_psi", vis),
        "abs_e_theta_deg_2nd_half": mean_abs("e_theta", vis & late),
        "abs_e_d_mm_2nd_half": mean_abs("e_d", vis & late),
        "mean_abs_dq_cmd": float(dq.mean()),
        "max_abs_dq_cmd": float(dq.max()),
        "q_travel_rad": float(np.abs(np.diff(np.stack((log["q1"], log["q2"])), axis=1)).sum()),
        "limit_frac": float(((np.stack((log["q1"], log["q2"]), 1) < Q_MIN + 0.05) | (np.stack((log["q1"], log["q2"]), 1) > Q_MAX - 0.05)).any(1).mean()),
        "mean_abs_ddq_cmd": float(np.abs(np.diff(dq)).mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=str, default=None)
    p.add_argument("--model", type=str, default=os.path.join(HERE, "twolink.xml"))
    p.add_argument("--controllers", type=str, default="rl,ik,zero")
    p.add_argument("--scenarios", type=str, default=",".join(SCENARIOS))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--ideal_actuator", action="store_true")
    p.add_argument("--no_noise", action="store_true")
    p.add_argument("--no_stiction", action="store_true")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--ik_args", type=str, default=None)
    p.add_argument("--record", type=str, default=None)
    args = p.parse_args()
    controllers = args.controllers.split(",")
    if "rl" in controllers and not args.policy:
        p.error("--policy is required for the rl controller")
    scenarios = args.scenarios.split(",")

    if args.viewer:
        run_viewer(args, controllers, scenarios)
        return
    if args.record:
        os.makedirs(args.record, exist_ok=True)
        for c in controllers:
            for s in scenarios:
                m = mujoco.MjModel.from_xml_path(args.model)
                d = mujoco.MjData(m)
                path = os.path.join(args.record, f"{s}_{c}.mp4")
                rec = Recorder(m, path)
                log = run_episode(args.model, c, s, 0, args, md=(m, d), recorder=rec)
                rec.close()
                summ = summarize(log)
                print(f"VIDEO {path}  |eθ| {summ['abs_e_theta_deg']:.2f} deg  |ed| {summ['abs_e_d_mm']:.1f} mm  visible {summ['visible_frac']:.2f}")
        return

    res = {"args": vars(args), "results": {}}
    traces = {}
    for s in scenarios:
        for c in controllers:
            per_seed = [summarize(log) for log in (run_episode(args.model, c, s, seed, args) for seed in range(args.seeds))]
            res["results"][f"{s}/{c}"] = {k: float(np.nanmean([x[k] for x in per_seed])) for k in per_seed[0]}
            traces[(s, c)] = run_episode(args.model, c, s, 0, args)
    out_dir = args.out or os.path.join(SIM, "outputs", "sim2sim", time.strftime("%Y-%m-%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(res, f, indent=1)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for s in scenarios:
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for c in controllers:
            log = traces[(s, c)]
            for ax, key, label in zip(axes, ("e_theta", "e_d", "e_psi"), ("e_θ (deg)", "e_d (mm)", "e_ψ (deg)")):
                ax.plot(log["t"], np.where(log["vis"] > 0.5, log[key], np.nan), label=c)
                ax.set_ylabel(label)
                ax.axhline(0.0, color="grey", lw=0.5)
        axes[0].set_title(f"MuJoCo sim2sim, scenario {s}, seed 0")
        axes[0].legend()
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{s}.png"), dpi=110)
        plt.close(fig)

    width = max(len(k) for k in res["results"])
    print("SIM2SIM_RESULT", out_dir)
    print(f"{'scenario/controller':{width}s}  vis   |eθ|°  |ed|mm  |eψ|°  |dq|    travel  limit")
    for k, v in res["results"].items():
        print(f"{k:{width}s}  {v['visible_frac']:.2f}  {v['abs_e_theta_deg']:5.2f}  {v['abs_e_d_mm']:6.1f}  {v['abs_e_psi_deg']:5.1f}  {v['mean_abs_dq_cmd']:.4f}  {v['q_travel_rad']:6.2f}  {v['limit_frac']:.2f}")


def run_viewer(args, controllers, scenarios):
    import mujoco.viewer

    for c in controllers:
        for s in scenarios:
            m = mujoco.MjModel.from_xml_path(args.model)
            d = mujoco.MjData(m)
            print(f"[viewer] controller={c} scenario={s} (close the window to go to the next one)")
            with mujoco.viewer.launch_passive(m, d) as v:
                v.cam.lookat[:] = (0.15, 0.1, 0.15)
                v.cam.distance = 0.9
                v.cam.azimuth = -120
                v.cam.elevation = -25
                log = run_episode(args.model, c, s, 0, args, viewer=v, md=(m, d))
                print(json.dumps(summarize(log)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted")
        sys.stdout.flush()
        os._exit(130)
    sys.stdout.flush()
    os._exit(0)
