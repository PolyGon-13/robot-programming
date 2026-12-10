import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import run_sim2sim as rs

LOST_SCENARIOS = ("static", "lateral", "orbit")
LOST_DURATIONS = (1.0, 2.0, 5.0)
LOST_START = 5.0


MODEL = os.path.join(HERE, "twolink.xml")


def set_fov(tan_h, tan_v):
    def visible(p, r):
        z = p[2]
        if not (0.08 < z < 1.5):
            return False
        if abs(p[0]) + rs.MARKER_HALF >= z * tan_h or abs(p[1]) + rs.MARKER_HALF >= z * tan_v:
            return False
        return -r[2, 2] > np.cos(np.radians(70))

    rs.visible = visible


def episode(task):
    policy, ctrl, scenario, seed, lost_s = task
    orig = rs.Sensor.measure
    count = {"n": 0}

    def measure(self, p, r, vis):
        m = orig(self, p, r, vis)
        n = count["n"]
        count["n"] += 1
        fps = 1.0 / rs.TICK_DT
        if lost_s > 0 and LOST_START * fps <= n < (LOST_START + lost_s) * fps:
            return None
        return m

    rs.Sensor.measure = measure
    args = argparse.Namespace(policy=policy, ik_args=None, ideal_actuator=False, no_noise=False, no_stiction=False,
                              duration=20.0)
    log = rs.run_episode(MODEL, ctrl, scenario, seed, args)
    rs.Sensor.measure = orig
    s = rs.summarize(log)
    s["max_abs_q"] = float(np.max(np.abs(np.stack((log["q1"], log["q2"])))))
    if lost_s > 0:
        t = log["t"]
        w = (t >= LOST_START) & (t < LOST_START + lost_s)
        q = np.stack((log["q1"], log["q2"]))[:, w]
        s["lost_travel_rad"] = float(np.abs(np.diff(q, axis=1)).sum())
        s["vis_after"] = float(log["vis"][t >= LOST_START + lost_s].mean())
    return task, s


def main():
    global MODEL
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--controllers", default="rl")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--fov", type=float, nargs=2, default=None)
    p.add_argument("--rl_hold_after", type=float, default=0.0)
    p.add_argument("--rl_action_ema", type=float, default=0.0)
    p.add_argument("--seed_offset", type=int, default=0)
    a = p.parse_args()
    MODEL = os.path.abspath(a.model)
    if a.fov is not None:
        set_fov(*a.fov)
    rs.RL_HOLD_AFTER = a.rl_hold_after
    rs.RL_ACTION_EMA = a.rl_action_ema
    tasks = []
    for ctrl in a.controllers.split(","):
        for sc_name in rs.SCENARIOS:
            tasks += [(a.policy, ctrl, sc_name, seed, 0.0) for seed in range(a.seed_offset, a.seed_offset + a.seeds)]
        for sc_name in LOST_SCENARIOS:
            for d in LOST_DURATIONS:
                tasks += [(a.policy, ctrl, sc_name, seed, d) for seed in range(a.seed_offset, a.seed_offset + a.seeds)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(episode, tasks)
    groups = {}
    for (pol, ctrl, sc_name, seed, lost_s), s in res:
        key = f"{sc_name}/{ctrl}" if lost_s == 0 else f"lost{lost_s:g}_{sc_name}/{ctrl}"
        groups.setdefault(key, []).append(s)
    out = {k: {m: float(np.nanmean([r[m] for r in v])) for m in v[0]} for k, v in groups.items()}
    for ctrl in a.controllers.split(","):
        base = [out[f"{s}/{ctrl}"] for s in rs.SCENARIOS]
        lost = [out[f"lost{d:g}_{s}/{ctrl}"] for s in LOST_SCENARIOS for d in LOST_DURATIONS]
        out[f"summary/{ctrl}"] = {
            "mean_visible": float(np.mean([b["visible_frac"] for b in base])),
            "mean_abs_e_theta_deg": float(np.mean([b["abs_e_theta_deg"] for b in base])),
            "mean_abs_e_d_mm": float(np.mean([b["abs_e_d_mm"] for b in base])),
            "mean_dq_cmd": float(np.mean([b["mean_abs_dq_cmd"] for b in base])),
            "mean_vis_after_lost": float(np.mean([x["vis_after"] for x in lost])),
            "static_e_theta_deg": out[f"static/{ctrl}"]["abs_e_theta_deg"],
            "static_e_d_mm": out[f"static/{ctrl}"]["abs_e_d_mm"],
        }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"policy": a.policy, "seeds": a.seeds, "model": MODEL, "fov": a.fov, "rl_hold_after": a.rl_hold_after,
                   "results": out}, f, indent=1)
    print(f"{'key':24s} vis   e_th   e_d    dq     travel vis_after")
    for k, v in out.items():
        if k.startswith("summary"):
            continue
        print(f"{k:24s} {v['visible_frac']:.2f} {v['abs_e_theta_deg']:6.2f} {v['abs_e_d_mm']:6.1f} {v['mean_abs_dq_cmd']:.4f} "
              f"{v['q_travel_rad']:6.2f} {v.get('vis_after', float('nan')):.2f}")
    for k, v in out.items():
        if k.startswith("summary"):
            print(k, json.dumps({m: round(x, 3) for m, x in v.items()}))
    print(f"EVAL_SUITE_DONE {a.out} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
