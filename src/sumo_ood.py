#!/usr/bin/env python3
"""Full transferability battery in SUMO (mirrors the microsim OOD table): driver, lane-count,
density, penetration, and compound-stress conditions, for one controller. One-factor-at-a-time
from the baseline (3 lanes, 24 veh, 25% MPR, matched human vType). Writes
results/sumo_ood_<method>.csv, one row per condition.

Run from the repository root:  python src/sumo_ood.py --method qmix --episodes 25
"""
import argparse, csv, os, subprocess, sys

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = {}                                          # matched-to-microsim human vType
AIDM = {"HTAU": "1.0", "HMINGAP": "1.5"}           # aggressive IDM car-following
AMOB = {"HLCSG": "5.0", "HLCAS": "3.0"}            # aggressive LC2013 lane-changing
HET  = {"HET_DRIVERS": "1"}                         # heterogeneous IDM population

# (name, lanes, num_svs, penetration, env-overrides)
CONDS = [
    ("baseline",                 3, 24, 0.25, BASE),
    ("Driver: aggressive-IDM",   3, 24, 0.25, AIDM),
    ("Driver: heterogeneous",    3, 24, 0.25, HET),
    ("Driver: aggressive-MOBIL", 3, 24, 0.25, AMOB),
    ("Lanes: 2",                 2, 24, 0.25, BASE),
    ("Lanes: 4",                 4, 24, 0.25, BASE),
    ("Lanes: 5",                 5, 24, 0.25, BASE),
    ("Density: 12",              3, 12, 0.25, BASE),
    ("Density: 18",              3, 18, 0.25, BASE),
    ("Density: 30",              3, 30, 0.25, BASE),
    ("Density: 36",              3, 36, 0.25, BASE),
    ("Penetration: 0.10",        3, 24, 0.10, BASE),
    ("Penetration: 0.40",        3, 24, 0.40, BASE),
    ("Penetration: 0.50",        3, 24, 0.50, BASE),
    ("Stress: aMOBILx4ln",       4, 24, 0.25, AMOB),
    ("Stress: aMOBILx36x0.4",    3, 36, 0.40, AMOB),
    ("Stress: heterx4lnx36x0.4", 4, 36, 0.40, HET),
]

CKPT = {
    "iql":    "checkpoints/iql/seed1.pt",
    "vdn":    "checkpoints/vdn/seed1.pt",
    "qmix":   "checkpoints/qmix/seed1.pt",
    "mobil":  "checkpoints/qmix/seed1.pt",   # ignored by the rule baseline
    "cmobil": "checkpoints/qmix/seed1.pt",   # cooperative rule (GREEDY_* env)
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(CKPT))
    ap.add_argument("--episodes", type=int, default=25)
    ap.add_argument("--horizon", type=float, default=60.0)
    ap.add_argument("--lcmode", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="run only the first N conditions (0=all)")
    a = ap.parse_args()
    controller = "cav" if a.method in ("mobil", "cmobil") else "drlcav"
    ckpt = CKPT[a.method]
    base_env = dict(os.environ)
    if a.method == "cmobil":
        base_env["GREEDY_FOLLOW_CAV"] = "1"; base_env["GREEDY_MOBIL"] = "1"
    conds = CONDS[:a.limit] if a.limit else CONDS
    rows = []
    for i, (name, lanes, nsv, pen, envd) in enumerate(conds):
        env = {**base_env, **envd}
        scn = f"sumo_scn/ood_{a.method}_{i}"
        subprocess.run([PY, os.path.join(HERE, "make_scenario.py"), "--lanes", str(lanes), "--num-svs", str(nsv),
                        "--penetration", str(pen), "--outdir", scn], env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        outcsv = f"/tmp/ood_{a.method}_{i}.csv"
        if os.path.exists(outcsv):
            os.remove(outcsv)
        cmd = [PY, "-u", os.path.join(HERE, "sumo_eval.py"), "--controller", controller, "--checkpoint", ckpt,
               "--lanes", str(lanes), "--num-svs", str(nsv), "--penetration", str(pen),
               "--episodes", str(a.episodes), "--horizon", str(a.horizon),
               "--lcmode", str(a.lcmode), "--sumocfg", f"{scn}/road.sumocfg", "--out", outcsv]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        rec = list(csv.DictReader(open(outcsv)))[-1] if os.path.exists(outcsv) else {}
        if not rec:
            print(f"[{a.method}] {name:28s} FAILED\n{r.stdout[-800:]}\n{r.stderr[-800:]}", flush=True)
        plat = rec.get("platoon_mean", "nan"); hlc = rec.get("human_lc_per_veh_mean", "nan")
        clc = rec.get("lc_per_veh_mean", "nan")
        print(f"[{a.method}] {name:28s} plat={plat:.6}... humanLC={hlc:.6}... cavLC={clc:.6}..."
              if rec else f"[{a.method}] {name} nores", flush=True)
        rows.append({"method": a.method, "condition": name, "lanes": lanes, "num_svs": nsv,
                     "penetration": pen, "platoon": plat, "platoon_std": rec.get("platoon_std", "nan"),
                     "human_lc": hlc, "cav_lc": clc, "collision": rec.get("collision_mean", "nan"),
                     "speed": rec.get("speed_mean", "nan")})
    os.makedirs("results", exist_ok=True)
    outpath = f"results/sumo_ood_{a.method}.csv"
    with open(outpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", outpath, flush=True)


if __name__ == "__main__":
    main()
