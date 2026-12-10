import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
ISAAC_PY = os.path.expanduser("~/miniconda3/envs/isaacsim/bin/python")

MAX_DQ = 0.030
MIN_REFIND = 0.90
MIN_VISIBLE = 0.985


def score(summary):
    ok = (summary["mean_dq_cmd"] <= MAX_DQ and summary["mean_vis_after_lost"] >= MIN_REFIND
          and summary["mean_visible"] >= MIN_VISIBLE)
    return summary["mean_abs_e_theta_deg"] + summary["mean_abs_e_d_mm"] / 20.0, ok


def evaluate(npz, out, seeds, hold):
    subprocess.run([sys.executable, os.path.join(HERE, "eval_suite.py"), "--policy", npz, "--seeds", str(seeds),
                    "--workers", "12", "--rl_hold_after", str(hold), "--out", out],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.load(open(out))["results"]["summary/rl"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--hold", type=float, default=0.3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run = os.path.abspath(a.run)
    ckpts = sorted(glob.glob(os.path.join(run, "model_*.pt")), key=lambda f: int(f.rsplit("_", 1)[1][:-3]))
    its = [int(f.rsplit("_", 1)[1][:-3]) for f in ckpts]
    first = its[0]
    chosen = [(i, f) for i, f in zip(its, ckpts) if (i - first) % a.every == 0 or i == its[-1]]
    os.makedirs(os.path.join(run, "exported"), exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for it, ck in chosen:
        npz = os.path.join(run, "exported", f"policy_{it}.npz")
        if not os.path.exists(npz):
            subprocess.run([ISAAC_PY, os.path.join(SIM, "scripts", "export_policy_npz.py"), "--run", run,
                            "--checkpoint", ck, "--out", npz], check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        s = evaluate(npz, os.path.join(a.out, f"it{it}.json"), a.seeds, a.hold)
        sc, ok = score(s)
        rows.append({"it": it, "npz": npz, "score": sc, "ok": ok, **s})
        print(f"it {it:5d} score {sc:.3f} {'OK ' if ok else 'BAD'} e_th {s['mean_abs_e_theta_deg']:.2f} "
              f"e_d {s['mean_abs_e_d_mm']:.1f} dq {s['mean_dq_cmd']:.4f} refind {s['mean_vis_after_lost']:.3f} "
              f"vis {s['mean_visible']:.3f} static {s['static_e_theta_deg']:.2f}/{s['static_e_d_mm']:.1f}", flush=True)
    good = [r for r in rows if r["ok"]]
    best = min(good, key=lambda r: r["score"]) if good else None
    json.dump({"run": run, "rows": rows, "best": best}, open(os.path.join(a.out, "scores.json"), "w"), indent=1)
    print("BEST", json.dumps(best and {k: best[k] for k in ("it", "score", "npz")}))


if __name__ == "__main__":
    main()
