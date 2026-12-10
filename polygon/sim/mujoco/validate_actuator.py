import argparse
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_sim2sim as rs
from fit_motor_response import fit_run, harmonic

FREQS = (0.25, 0.5, 0.75, 1.0, 1.25)
AMP = 0.3
CYCLES = 4
FADE = 1.0
MARKER_CAM = np.array([0.1666, -0.1114, 0.5464])


def run(joint, freq, seed, model):
    m = mujoco.MjModel.from_xml_path(model)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    base = np.array([0.0015, 1.5709])
    d.qpos[:] = base
    mujoco.mj_forward(m, d)
    site = m.site("color_optical").id
    mk = m.body("marker").mocapid[0]
    cp, cr = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
    mp = cp + cr @ MARKER_CAM
    mr = cr @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    d.mocap_pos[mk] = mp
    act = rs.Actuator(rng, False, True)
    act.reset(base)
    sens = rs.Sensor(rng, True)
    rep = rs.StateReporter(rng, True, base)
    steady = CYCLES / freq
    total = steady + 2 * FADE
    n_sub = int(round(rs.TICK_DT / m.opt.timestep))
    st_t, st_q, mk_t, mk_b = [], [], [], []
    pending = []
    last_rep = None
    for k in range(int(round((total + 0.5) / rs.TICK_DT))):
        t = k * rs.TICK_DT
        tt = min(t, total)
        env = 0.5 - 0.5 * math.cos(math.pi * tt / FADE) if tt < FADE else (
            0.5 - 0.5 * math.cos(math.pi * (total - tt) / FADE) if tt > FADE + steady else 1.0)
        q_cmd = base.copy()
        q_cmd[joint - 1] += env * AMP * math.sin(2 * math.pi * freq * tt)
        mujoco.mj_forward(m, d)
        cp, cr = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
        p_true = cr.T @ (mp - cp)
        meas = sens.measure(p_true, cr.T @ mr, True)
        if meas is not None:
            pending.append((t + sens.latency, meas))
        while pending and pending[0][0] <= t + 1e-9:
            pt, me = pending.pop(0)
            mk_t.append(t)
            mk_b.append(math.atan2(me[0][0], me[0][2]))
        rep.poll(t)
        if last_rep is None or not np.array_equal(rep.value, last_rep):
            st_t.append(t)
            st_q.append(rep.value[joint - 1])
            last_rep = rep.value.copy()
        act.command(q_cmd, t)
        for i in range(n_sub):
            d.qpos[:2] = act.physics(m.opt.timestep, t + i * m.opt.timestep)
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        rep.record(t + rs.TICK_DT, d.qpos[:2])
    w = 2 * np.pi * freq
    t0, t1 = FADE + 1.0 / freq, FADE + steady
    hq = harmonic(np.array(st_t), np.array(st_q), 0.0, w, t0, t1, AMP)
    hb = harmonic(np.array(mk_t), np.array(mk_b), 0.0, w, t0, t1, AMP)
    return abs(hq), -np.angle(hq) / w, -np.angle(hb) / w


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--model", default=os.path.join(HERE, "twolink.xml"))
    p.add_argument("--state_config", default="rx50")
    a = p.parse_args()
    import glob
    meas = []
    data = os.path.join(rs.REPO, "data", "motor_response")
    for meta in sorted(glob.glob(os.path.join(data, "motor_response_sine_*_meta.json"))):
        meas += fit_run(meta[: -len("_meta.json")])
    print("joint freq | real: state gain, state delay ms, camera delay ms | sim (mean of seeds) | diff")
    for joint in (1, 2):
        for f in FREQS:
            real = [r for r in meas if r["joint"] == joint and abs(r["freq"] - f) < 1e-6 and r["rate"] == 50.0]
            real_state = [r for r in real if r["config"] == a.state_config] or real
            sim = np.array([run(joint, f, s, a.model) for s in range(a.seeds)]).mean(0)
            if real:
                rg = np.mean([r["state_gain"] for r in real_state])
                rd = np.mean([r["state_delay"] for r in real_state])
                rc = np.mean([r["camera_delay"] for r in real])
                print(f"q{joint} {f:.2f} | {rg:.3f} {1000 * rd:4.0f} {1000 * rc:4.0f} | {sim[0]:.3f} {1000 * sim[1]:4.0f} "
                      f"{1000 * sim[2]:4.0f} | {sim[0] - rg:+.3f} {1000 * (sim[1] - rd):+4.0f} {1000 * (sim[2] - rc):+4.0f}")
            else:
                print(f"q{joint} {f:.2f} | (no real data) | {sim[0]:.3f} {1000 * sim[1]:4.0f} {1000 * sim[2]:4.0f}")


if __name__ == "__main__":
    main()
