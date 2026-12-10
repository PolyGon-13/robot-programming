import argparse
import csv
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(path):
    rows = list(csv.DictReader(open(path)))
    return {k: (np.array([float(r[k]) for r in rows]) if k != "label" else [r[k] for r in rows]) for k in rows[0]}


def harmonic(t, y, t_start, w, t0, t1, amp):
    m = (t >= t0) & (t <= t1)
    tt = t[m] - t_start
    a = np.c_[np.sin(w * tt), np.cos(w * tt), np.ones_like(tt), tt - tt.mean()]
    c = np.linalg.lstsq(a, y[m], rcond=None)[0]
    return complex(c[0], c[1]) / amp


def fit_run(prefix):
    st = load(prefix + "_state.csv")
    mk = load(prefix + "_marker.csv")
    meta = json.load(open(prefix + "_meta.json"))
    bearing = np.arctan2(mk["x"], mk["z"])
    out = []
    for seg in meta["segments"]:
        j, f = seg["joint"], seg.get("freq", meta["freq"])
        w = 2 * np.pi * f
        t0 = seg["t_start"] + meta["fade"] + 1.0 / f
        t1 = seg["t_start"] + meta["fade"] + meta["cycles"] / f
        hq = harmonic(st["t"], st[f"qpos{j}"], seg["t_start"], w, t0, t1, meta["amp"])
        hb = harmonic(mk["t"], bearing, seg["t_start"], w, t0, t1, meta["amp"])
        out.append({"run": os.path.basename(prefix), "joint": j, "rate": seg["rate"], "freq": f,
                    "config": seg.get("config", "old"), "state_gain": abs(hq),
                    "state_delay": -np.angle(hq) / w, "camera_gain": abs(hb), "camera_delay": -np.angle(hb) / w})
    return out


def fit_model(rows, key_gain, key_delay):
    w = np.array([2 * np.pi * r["freq"] for r in rows])
    taus = []
    for r, wi in zip(rows, w):
        g = r[key_gain]
        taus.append(np.sqrt(max(1.0 / g ** 2 - 1.0, 0.0)) / wi)
    tau = float(np.median(taus))
    pure = [r[key_delay] - np.arctan(wi * tau) / wi for r, wi in zip(rows, w)]
    return tau, float(np.median(pure)), taus, pure


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(REPO, "data", "motor_response"))
    a = p.parse_args()
    rows = []
    for meta in sorted(glob.glob(os.path.join(a.data, "motor_response_sine_*_meta.json"))):
        rows += fit_run(meta[: -len("_meta.json")])
    for r in rows:
        print(f"{r['run']} q{r['joint']} rate {r['rate']:4.0f} {r['config']:6s} f {r['freq']:.2f}  state gain {r['state_gain']:.3f} "
              f"delay {1000 * r['state_delay']:4.0f} ms  camera delay {1000 * r['camera_delay']:4.0f} ms")
    rows = [r for r in rows if r["config"] == "old"]
    tau, pure_state, _, ps = fit_model(rows, "state_gain", "state_delay")
    pure_cam = float(np.median([r["camera_delay"] - np.arctan(2 * np.pi * r["freq"] * tau) / (2 * np.pi * r["freq"])
                                for r in rows]))
    print(f"FIT first-order tau {tau:.3f} s, command->state pure delay {pure_state:.3f} s "
          f"(spread {min(ps):.3f}-{max(ps):.3f}), command->camera pure delay {pure_cam:.3f} s")


if __name__ == "__main__":
    main()
