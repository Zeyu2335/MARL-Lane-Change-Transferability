#!/usr/bin/env python3
"""
Transferability sweep: runs the OFAT cells (+ a few stress cells) for BOTH controllers
(DRLCAV and the rule-based MOBIL-CAV baseline) and writes one tidy CSV.

Each cell deviates from the in-distribution reference (driver=baseline, lanes=3,
num_svs=24, penetration=ID) on one axis (OFAT) or several (stress). The CSV has one row
per (cell x controller); plot degradation vs the ID rows per metric.

Usage:
  python src/eval_sweep.py --checkpoint checkpoints/qmix/seed1.pt --episodes 100 --out results/micro_ood_qmix.csv
  # quick pass: --episodes 20
"""
import argparse
import torch
import eval_transfer as et

ID = dict(driver="baseline", lanes=3, num_svs=24, penetration=None)


def cells():
    out = []
    out.append({**ID, "axis": "reference"})
    # A. driver behavior
    for d in ["aggressive_idm", "heterogeneous", "aggressive_mobil"]:
        out.append({**ID, "driver": d, "axis": "driver"})
    # B. lanes (3 is the reference; 2/4/5 are OOD)
    for L in [2, 4, 5]:
        out.append({**ID, "lanes": L, "axis": "lanes"})
    # C1. density
    for n in [12, 18, 30, 36]:
        out.append({**ID, "num_svs": n, "axis": "density"})
    # C2. penetration (below/above training range)
    for pen in [0.10, 0.40, 0.50]:
        out.append({**ID, "penetration": pen, "axis": "penetration"})
    # Phase 2: targeted stress factorial (worst-case combinations)
    out.append({"driver": "aggressive_mobil", "lanes": 4, "num_svs": 24, "penetration": None, "axis": "stress"})
    out.append({"driver": "aggressive_mobil", "lanes": 3, "num_svs": 36, "penetration": 0.40, "axis": "stress"})
    out.append({"driver": "heterogeneous", "lanes": 4, "num_svs": 36, "penetration": 0.40, "axis": "stress"})
    return out


if __name__ == "__main__":
    import sys
    p = argparse.ArgumentParser(description="Run the transferability sweep -> CSV.")
    p.add_argument("--checkpoint", type=str, default=None, help="ego DRLCAV checkpoint")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--out", type=str, default="sweep_results.csv")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--controllers", nargs="+", default=["drlcav", "cav"], choices=["drlcav", "cav"])
    p.add_argument("--index", type=int, default=None, help="run ONLY the Nth (cell,controller) combo")
    p.add_argument("--count", action="store_true", help="print number of (cell,controller) combos and exit")
    a = p.parse_args()

    cs = cells()
    combos = [(c, ctrl) for c in cs for ctrl in a.controllers]   # deterministic order
    if a.count:
        print(len(combos)); sys.exit(0)
    if "drlcav" in a.controllers and not a.checkpoint:
        p.error("--checkpoint required (drlcav combos present)")
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}")

    if a.index is not None:
        if a.index >= len(combos):
            print(f"index {a.index} >= {len(combos)} combos; nothing to do"); sys.exit(0)
        todo = [(a.index, combos[a.index])]
    else:
        todo = list(enumerate(combos))

    for i, (c, ctrl) in todo:
        ck = a.checkpoint if ctrl == "drlcav" else None
        print(f"\n[combo {i}/{len(combos)}] axis={c['axis']} controller={ctrl}")
        res = et.run(ctrl, c["driver"], c["lanes"], c["num_svs"], c["penetration"], a.episodes, ck, dev)
        res["axis"] = c["axis"]
        et.append_csv(a.out, res)
    print(f"\ndone ({len(todo)} combo(s)) -> {a.out}")
