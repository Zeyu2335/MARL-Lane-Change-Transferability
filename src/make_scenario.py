#!/usr/bin/env python3
"""
make_scenario.py — generate a straight N-lane SUMO scenario (net + route + sumocfg) that
mirrors the microsim freeway eval cell, for use with sumo_eval.py.

Matches the microsim conventions:
  * straight freeway, `lanes` lanes (theta=0, so sumo_eval's flat coordinate frame is exact)
  * `num_svs` vehicles present at t=0, of which floor(num_svs * penetration) are DRLCAV
    (same int() rule as _microsim.py: numcav = int(numSvs * descavrate))
  * desired speed VD=20 m/s; vehicles spread along the road so density ~ matches the microsim
  * humans driven by SUMO (IDM car-following + LC2013 lane change) = the "different traffic model"

Run on Rivanna AFTER:  module load gcc/14.2.0 openmpi/5.0.7 sumo/1.25.0
Example:
  python src/make_scenario.py --lanes 3 --num-svs 24 --penetration 0.25 --outdir sumo_scn/L3_N24_p25
"""
import argparse, os, subprocess, random

VD = 20.0          # desired speed [m/s]  (matches _constants.VD)
VEH_LEN = 5.0      # vehicle length [m]   (TODO: match microsim vehicle length if different)
MINGAP = 2.8       # IDM jam gap s0 = microsim `d` [m]

NODES = """<nodes>
  <node id="A" x="0.0"   y="0.0"/>
  <node id="B" x="{L:.1f}" y="0.0"/>
</nodes>
"""

EDGES = """<edges>
  <edge id="main" from="A" to="B" numLanes="{lanes}" speed="{spd:.1f}"/>
</edges>
"""

# vType notes: IDM car-following params MATCHED to the microsim humans (a=2.0, b=3.0, s0=2.8,
# T=1.2, delta=4). Desired-speed heterogeneity matched via edge speed = VD and
# speedFactor=normc(1.0,0.1,0.9,1.1) -> desired ~ N(VD, 0.1*VD) clipped [0.9,1.1]*VD = [18,22],
# i.e. the microsim's clipped_normal(20, std=2, [18,22]). maxSpeed kept high so the cap doesn't
# nullify the spread. CAVs use speedFactor 1.0 (desired exactly VD), like the microsim CAVs.
# (SUMO has no MOBIL; humans still use LC2013 for lane-changing.)
VTYPES = """  <vType id="human"  vClass="passenger" length="{L}" minGap="{hmg}" maxSpeed="30"
         accel="{ha}" decel="{hd}" tau="{ht}" delta="4" carFollowModel="IDM" laneChangeModel="LC2013"
         lcSpeedGain="{lcsg}" lcAssertive="{lcas}"
         speedFactor="normc(1.0,0.1,0.9,1.1)" color="1,1,0"/>
  <vType id="drlcav" vClass="passenger" length="{L}" minGap="{g}" maxSpeed="30"
         accel="2.0" decel="3.0" tau="1.2" delta="4" carFollowModel="IDM" laneChangeModel="LC2013"
         speedFactor="1.0" color="1,0,0"/>
  <vType id="cav"    vClass="passenger" length="{L}" minGap="{g}" maxSpeed="30"
         accel="2.0" decel="3.0" tau="1.2" delta="4" carFollowModel="IDM" laneChangeModel="LC2013"
         speedFactor="1.0" color="0,0.4,1"/>
"""
HET_VTYPES = """  <vType id="human_c" vClass="passenger" length="{L}" minGap="2.5" maxSpeed="30"
         accel="0.8" decel="1.5" tau="2.0" delta="4" carFollowModel="IDM" laneChangeModel="LC2013"
         speedFactor="normc(1.0,0.1,0.9,1.1)" color="0,1,0.4"/>
  <vType id="human_n" vClass="passenger" length="{L}" minGap="2.0" maxSpeed="30"
         accel="1.0" decel="2.0" tau="1.5" delta="4" carFollowModel="IDM" laneChangeModel="LC2013"
         speedFactor="normc(1.0,0.1,0.9,1.1)" color="1,1,0"/>
  <vType id="human_a" vClass="passenger" length="{L}" minGap="1.5" maxSpeed="30"
         accel="2.0" decel="3.0" tau="1.0" delta="4" carFollowModel="IDM" laneChangeModel="LC2013"
         speedFactor="normc(1.0,0.1,0.9,1.1)" color="1,0.5,0"/>
"""


SUMOCFG = """<configuration>
  <input>
    <net-file value="road.net.xml"/>
    <route-files value="route.rou.xml"/>
  </input>
  <time><begin value="0"/><end value="{end}"/></time>
  <processing><step-length value="0.1"/></processing>
</configuration>
"""


def write_route(outdir, lanes, num_svs, penetration, seed, baseline=False):
    """Write ONLY route.rou.xml (net stays). Called per-episode with a different seed to
    randomize vehicle placement -> real episode-to-episode variance (mirrors microsim init)."""
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed)
    n_drl = int(num_svs * penetration)                      # int() == microsim numcav rule
    drl_idx = set(rng.sample(range(num_svs), n_drl)) if n_drl else set()
    # the penetration vehicles are DRLCAV (treatment) or rule CAV (baseline); rest are human.
    drl_type = "cav" if baseline else "drlcav"
    other_type = "human"
    _het = bool(os.environ.get("HET_DRIVERS"))
    _het_types = ["human_c", "human_n", "human_a"]
    def human_type():
        return rng.choice(_het_types) if _het else "human"

    # spread vehicles: round-robin lanes, ~45 m within-lane spacing, all depart at t=0.
    # STAGGER each lane by a phase offset + large jitter so vehicles are NOT side-by-side
    # across lanes (else _lane_change_safe blocks every move). Mirrors microsim randomized init.
    spacing = float(os.environ.get("SPACING", "45.0"))  # true-density sweep knob
    per_lane_count = [0] * lanes
    rows = []
    for i in range(num_svs):
        lane = i % lanes
        base = 10.0 + lane * (spacing / lanes) + rng.uniform(0, spacing)   # seed-varying phase
        pos = base + per_lane_count[lane] * spacing + rng.uniform(0, spacing * 0.4)
        per_lane_count[lane] += 1
        vt = drl_type if i in drl_idx else human_type()
        rows.append((i, vt, lane, pos))

    with open(os.path.join(outdir, "route.rou.xml"), "w") as f:
        f.write("<routes>\n")
        f.write(VTYPES.format(L=VEH_LEN, g=MINGAP, hmg=os.environ.get("HMINGAP", str(MINGAP)), vd=VD, ha=os.environ.get("HACCEL","2.0"), hd=os.environ.get("HDECEL","3.0"), ht=os.environ.get("HTAU","1.2"), lcsg=os.environ.get("HLCSG","1.0"), lcas=os.environ.get("HLCAS","1.0")))
        if _het:
            f.write(HET_VTYPES.format(L=VEH_LEN))
        f.write('  <route id="r" edges="main"/>\n')
        for i, vt, lane, pos in sorted(rows, key=lambda r: (r[2], -r[3])):
            f.write(f'  <vehicle id="v{i}" type="{vt}" route="r" depart="0" '
                    f'departLane="{lane}" departPos="{pos:.1f}" departSpeed="{VD:.1f}"/>\n')
        f.write("</routes>\n")


def build(lanes, num_svs, penetration, length, end, outdir, seed, baseline=False):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "nodes.nod.xml"), "w") as f:
        f.write(NODES.format(L=length))
    with open(os.path.join(outdir, "edges.edg.xml"), "w") as f:
        f.write(EDGES.format(lanes=lanes, spd=VD))      # edge speed = VD -> speedFactor spreads [18,22]

    # build the net with netconvert (must be on PATH via the sumo module)
    net = os.path.join(outdir, "road.net.xml")
    subprocess.run([
        "netconvert",
        "--node-files", os.path.join(outdir, "nodes.nod.xml"),
        "--edge-files", os.path.join(outdir, "edges.edg.xml"),
        "-o", net, "--no-turnarounds", "true",
    ], check=True)

    write_route(outdir, lanes, num_svs, penetration, seed, baseline)

    with open(os.path.join(outdir, "road.sumocfg"), "w") as f:
        f.write(SUMOCFG.format(end=end))

    n_cav = int(num_svs * penetration)
    print(f"built {outdir}: lanes={lanes} num_svs={num_svs} pen={penetration} "
          f"-> {n_cav} {'cav' if baseline else 'drlcav'} + {num_svs - n_cav} human")
    return outdir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--num-svs", type=int, default=24)
    p.add_argument("--penetration", type=float, default=0.25)   # ID ~ 0.25
    p.add_argument("--length", type=float, default=3000.0)      # long enough: no exits in `end`s
    p.add_argument("--end", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", action="store_true",
                   help="non-DRLCAV vehicles are rule CAVs (type cav) instead of humans")
    p.add_argument("--outdir", default="sumo_scn/L3_N24_p25")
    a = p.parse_args()
    build(a.lanes, a.num_svs, a.penetration, a.length, a.end, a.outdir, a.seed, a.baseline)
