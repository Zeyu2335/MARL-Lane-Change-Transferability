#!/usr/bin/env python3
"""Diagnostic: sweep a HUMAN MOBIL lane-change parameter with the RL policy FROZEN, and measure
how the learned CAV metric (platoon rate) responds. --param selects the knob:
  athr  : incentive threshold (how OFTEN humans change lanes = frequency)
  bsafe : safe deceleration of the new follower (how TIGHT a gap they accept = gap acceptance)
Each comma-separated level is a float (HOMOGENEOUS population) or 'het' (per-driver mix from HET)."""
import argparse, csv, numpy as np, random, torch
from _constants import VEHTYPE, RANDSEED, VEHLENGTH, VD, GEOMETRY
from _microsim import simulation
from train import build_args, build_agent, run_one_decision_interval

GEOM = {2: GEOMETRY.TWOLANE, 3: GEOMETRY.NONE, 4: GEOMETRY.FOURLANE}
HET = {"athr":  {"aggressive": 0.25, "normal": 1.0, "calm": 4.0},
       "bsafe": {"conservative": 1.5, "normal": 3.0, "aggressive": 6.0}}
DEFAULT_LEVELS = {"athr": "0.25,0.5,1.0,2.0,4.0,8.0,het",
                  "bsafe": "1.0,2.0,3.0,4.0,6.0,9.0,het"}


def mk_args(lanes):
    a = build_args(); a.geometry = GEOM[lanes]; return a


def drlcav_collision(sim, cav_ids):
    svs = sim.svs
    for i in range(len(svs)):
        vi = svs[i]
        for j in range(i + 1, len(svs)):
            vj = svs[j]
            if (vi.id not in cav_ids) and (vj.id not in cav_ids):
                continue
            if abs(vi.s - vj.s) < VEHLENGTH and abs(vi.l - vj.l) < 0.5:
                return True
    return False


def run_level(level, num_episodes, rl_agent, lanes, param="athr"):
    hetero = (str(level) == "het")
    np.random.seed(RANDSEED); random.seed(RANDSEED)
    XRTK = np.linspace(0, 3000, 2); YRTK = np.linspace(0, 0, 2)
    hlc, clc, plat, spd, coll = [], [], [], [], []
    for ep in range(num_episodes):
        sim = simulation(mk_args(lanes), XRTK, YRTK, CAVtype=3,
                         filename=f"/tmp/hlc_ep_{ep}.csv", rl_agent=rl_agent, explore=False)
        sim.explore = False
        humans = [sv for sv in sim.svs if sv.type == VEHTYPE.MOBIL]
        if hetero:
            for v in humans:
                setattr(v, param, HET[param][random.choice(list(HET[param]))])
        else:
            for v in humans:
                setattr(v, param, float(level))     # only this knob varies; others at defaults
        dis = sim.decision_interval_steps
        cavs = [sv for sv in sim.svs if sv.type == VEHTYPE.DRLCAV]
        cav_ids = {sv.id for sv in cavs}
        n_cav = max(1, len(cavs)); n_hum = max(1, len(humans))
        had_coll = 0; plat_sum = spd_sum = 0.0; intervals = 0; done = False
        while not done:
            _, done = run_one_decision_interval(sim, decision_interval_steps=dis)
            if drlcav_collision(sim, cav_ids):
                had_coll = 1
            plat_sum += sum(
                sim.obs_builder.is_in_platoon(sv, [o for o in sim.svs if o.id != sv.id])
                for sv in cavs) / n_cav
            spd_sum += float(np.mean([sv.v for sv in cavs]))
            intervals += 1
            if getattr(sim, "done", False):
                done = True
        hlc.append(sum(getattr(sv, "LC", 0) for sv in humans) / n_hum)
        clc.append(sum(getattr(sv, "LC", 0) for sv in cavs) / n_cav)
        plat.append(plat_sum / max(intervals, 1))
        spd.append(spd_sum / max(intervals, 1))
        coll.append(had_coll)
    ms = lambda x: (float(np.mean(x)), float(np.std(x)))
    return dict(cond=str(level), val=(float("nan") if hetero else float(level)),
                human_lc=ms(hlc), cav_lc=ms(clc), platoon=ms(plat), speed=ms(spd), coll=ms(coll))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--param", default="athr", choices=["athr", "bsafe"])
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--lanes", type=int, choices=[2, 3, 4], default=3)
    p.add_argument("--levels", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    a = p.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lv_str = a.levels or DEFAULT_LEVELS[a.param]
    levels = [t.strip() for t in lv_str.split(",")]
    levels = [t if t == "het" else float(t) for t in levels]
    XRTK = np.linspace(0, 3000, 2); YRTK = np.linspace(0, 0, 2)
    np.random.seed(RANDSEED); random.seed(RANDSEED); torch.manual_seed(RANDSEED)
    warm = simulation(mk_args(a.lanes), XRTK, YRTK, CAVtype=3, filename="/tmp/hlc_warm.csv", rl_agent=None)
    rl_agent = build_agent(warm, dev); rl_agent.load(a.checkpoint); rl_agent.epsilon = 0.0
    out = a.out or f"/tmp/hlc_sweep_{a.tag}.csv"
    rows = []
    for lv in levels:
        r = run_level(lv, a.episodes, rl_agent, a.lanes, a.param)
        print(f"[{a.tag}/{a.param}] {str(lv):>5} | humanLC {r['human_lc'][0]:5.2f} "
              f"| platoon {r['platoon'][0]:.3f}+-{r['platoon'][1]:.3f} | cavLC {r['cav_lc'][0]:.2f}", flush=True)
        rows.append(r)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "cond", "param_val", "human_lc", "human_lc_std", "cav_lc", "cav_lc_std",
                    "platoon", "platoon_std", "speed", "speed_std", "coll", "coll_std"])
        for r in rows:
            w.writerow([a.tag, r["cond"], r["val"], r["human_lc"][0], r["human_lc"][1], r["cav_lc"][0],
                        r["cav_lc"][1], r["platoon"][0], r["platoon"][1], r["speed"][0],
                        r["speed"][1], r["coll"][0], r["coll"][1]])
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
