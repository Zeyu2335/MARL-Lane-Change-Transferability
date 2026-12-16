#!/usr/bin/env python3
"""
sumo_eval.py  —  cross-simulator (SUMO/TraCI) evaluation bridge for the ego-centric DRLCAV.

PURPOSE
-------
Run the SAME trained policy (e.g. checkpoints/qmix/seed1.pt) and the SAME
controllers on the SAME road geometry, but let *SUMO* model the surrounding traffic
(human car-following + lane-changing) instead of the custom microsim. This is a sim-to-sim
transfer / robustness test: does the platooning advantage over the rule baseline survive in
an independent simulator?

DESIGN (fidelity-first)
-----------------------
The bridge REUSES the project's own code for everything the policy touches, so the
observation/action path is identical to `_microsim.py` (lines 724/745):
  * ObservationBuilder.build_observation(ego, svs, tls, obs, divs)   <- _input.py
  * DRLCAVAgent.select_action(obs, hidden, explore=False)            <- _drl_agent.py
  * DRLCAV/CAV longitudinal controller (ACC/CACC) via setCommand     <- _agents.py
Only the *traffic model* changes: human vehicles are driven by SUMO (Krauss/IDM + LC2013),
and the rule-based baseline ("cav") can be SUMO-native LC2013 for an independent comparison.

Each sim step we:
  1. read all vehicles from TraCI -> lightweight _Shim objects (and sync real controller
     objects for the DRLCAVs) using a straight N-lane freeway coordinate frame
     (theta=0, x=s=lane-position, y=(lane-1)*LANEWIDTH, tls/obs/divs EMPTY -> all lanes open);
  2. for each DRLCAV: build obs -> select_action (per-agent GRU hidden carried across steps)
     -> changeLane via TraCI + compute ua via the real controller -> setAcceleration;
  3. step SUMO and collect metrics that mirror eval_transfer.run.

WHAT IS WIRED vs WHAT YOU MUST FINISH  (search for "FIDELITY" / "TODO")
  WIRED:  obs build, policy query+GRU, action mapping, controller reuse, platoon/LC/
          collision/speed metrics, straight-net generator, CSV identical to eval_transfer.
  TODO :  (a) confirm SUMO net/route paths & vType ids; (b) energy/jerk/throughput formulas
          must be ported from the microsim definitions to be numerically comparable;
          (c) lane-change intent channel (ul) for SUMO-driven neighbors; (d) smoke-test on
          Rivanna (no SUMO here to run it). See the bottom of the file.

NOTE: numbers will NOT match the microsim absolutely (LC counting, platoon, collision all
depend on simulator conventions). Report this as RELATIVE robustness (DRLCAV vs baseline,
both in SUMO), not exact reproduction. Always run the baseline in SUMO too.

Usage:
  python src/sumo_eval.py --checkpoint checkpoints/qmix/seed1.pt \
        --lanes 3 --num-svs 24 --penetration 0.25 --episodes 50 --out sumo_sweep.csv
"""
import os
import sys
import argparse
import numpy as np
import torch

# ---- SUMO / TraCI ----------------------------------------------------------------------
# Requires SUMO installed and $SUMO_HOME set. On Rivanna: `module load sumo` (or conda).
if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import traci  # noqa: E402  (import after SUMO_HOME tools on path)

# ---- project code (REUSED, do not reimplement) -----------------------------------------
from _constants import VEHTYPE, LANEWIDTH, VD            # noqa: E402
from _input import ObservationBuilder                    # noqa: E402
from _agents import DRLCAV, CAV                           # noqa: E402
from _sensor import getFrontVeh                          # noqa: E402  (C-MOBIL greedy lane)
from _microsim import simulation                          # warm sim to size the policy net
from train import build_args, build_agent                # exact net builder used in eval
from make_scenario import write_route                     # per-episode route randomization
import eval_transfer as et                                # reuse append_csv + GEOM + summary shape

# policy action index -> simulator lane delta (must match _microsim.py:action_map)
ACTION_TO_LANE_DELTA = {0: -1, 1: 0, 2: 1}

# map SUMO vType id -> internal VEHTYPE. EDIT to match your .rou.xml vType ids.
VTYPE_TO_VEHTYPE = {
    "drlcav": VEHTYPE.DRLCAV,
    "cav":    VEHTYPE.CAV,     # rule baseline (or use SUMO-native LC2013 as the baseline)
    "human":  VEHTYPE.MOBIL,
}

DECISION_INTERVAL_S = 1.0     # policy decides at 1 Hz (matches training)
ROAD_LEN = 3000.0             # edge length [m]; MUST match make_scenario --length / the net
CONTROLLED = (VEHTYPE.CAV, VEHTYPE.DRLCAV)   # platoon/LC population (matches eval_transfer)


# =======================================================================================
# Vehicle shim: exposes exactly the attributes ObservationBuilder / _sensor / controller read
# =======================================================================================
class _Shim:
    """Mirror of a SUMO vehicle in the microsim's straight-freeway coordinate frame.

    Attributes consumed downstream (keep ALL of these in sync each step):
      id, x, y, s, v, a, theta, len, lane(int,1-based), l(continuous lane),
      ldot, numLanes, type, ul(lane-change intent), in_platoon, platoon_hold_steps
    """
    __slots__ = ("id", "x", "y", "s", "v", "a", "theta", "len", "lane", "l",
                 "ldot", "numLanes", "type", "ul", "in_platoon", "platoon_hold_steps")

    def __init__(self, vid, numLanes):
        self.id = vid
        self.numLanes = numLanes
        self.theta = 0.0          # straight road
        self.ldot = 0.0
        self.in_platoon = 0.0
        self.platoon_hold_steps = 0
        self.ul = 0               # set in sync (lane-change intent)

    def sync_from_traci(self, vid):
        lane_idx = traci.vehicle.getLaneIndex(vid)          # 0-based in SUMO
        self.lane = lane_idx + 1                            # internal lanes are 1-based
        self.l = float(self.lane)                           # discrete lateral (no sublane)
        self.s = traci.vehicle.getLanePosition(vid)         # distance along the edge [m]
        self.x = self.s                                     # straight road: x == s
        self.y = (self.lane - 1) * LANEWIDTH
        self.v = traci.vehicle.getSpeed(vid)
        self.a = traci.vehicle.getAcceleration(vid)
        self.len = traci.vehicle.getLength(vid)
        vt = traci.vehicle.getTypeID(vid).split("@")[0]     # strip any per-veh suffix
        self.type = VTYPE_TO_VEHTYPE.get(vt, VEHTYPE.MOBIL)
        # FIDELITY(ul): microsim local-grid channel 4 = lane-change INTENT (|ul-lane|>0).
        # SUMO neighbors driven by LC2013 don't expose a clean 1-step intent; we read the
        # pending lane-change signal as a proxy. Default 0 (no intent) if unavailable.
        try:
            state = traci.vehicle.getLaneChangeState(vid, 1)[0]  # to-the-left request bitset
            self.ul = self.lane + (1 if state & 0b1 else 0)      # crude; refine if needed
        except Exception:
            self.ul = self.lane
        return self


# =======================================================================================
# Evaluation driver
# =======================================================================================
class SumoEval:
    def __init__(self, checkpoint, lanes, num_svs, penetration, device,
                 sumocfg, controller="drlcav", step_length=0.1, seed=0, lc_mode=0):
        self.lc_mode = lc_mode                              # SUMO setLaneChangeMode for our CAVs
        self.controller = controller
        self.is_baseline = (controller == "cav")          # rule CAV baseline (CACC + MOBIL LC)
        self._cmobil = self.is_baseline and os.environ.get("GREEDY_FOLLOW_CAV", "0") == "1"  # cooperative C-MOBIL
        self.treat_type = VEHTYPE.CAV if self.is_baseline else VEHTYPE.DRLCAV
        self.numLanes = lanes
        self.num_svs = num_svs
        self.penetration = penetration
        self.device = device
        self.sumocfg = sumocfg
        self.step_length = step_length
        self.seed = seed
        self.decision_steps = max(1, int(round(DECISION_INTERVAL_S / step_length)))

        # ---- obs builder: SAME construction the microsim uses for a freeway ----
        self.obs_builder = ObservationBuilder(num_lanes=lanes)
        # freeway geometry -> empty dividers/obstacles/lights -> getOpenLanes = all lanes
        self.tls = []
        self.obs = [[], [], [], []]
        self.divs = [[], [], [], []]

        # ---- load policy EXACTLY as eval_transfer.run does ----
        # Build the net from a STANDARD 3-lane/24-veh warm microsim (ego-centric obs dims are
        # fixed regardless of lanes/num_svs), then load only agent_net (mixer is train-only).
        # Skipped for the rule baseline (no policy needed).
        self.agent = None
        if not self.is_baseline:
            XRTK = np.linspace(0, 3000, 2); YRTK = np.linspace(0, 0, 2)
            warm_args = build_args(); warm_args.geometry = et.GEOM[3]; warm_args.numSvs = 24
            warm = simulation(warm_args, XRTK, YRTK, CAVtype=3,
                              filename="/tmp/sumo_warm.csv", rl_agent=None)
            self.agent = build_agent(warm, device)
            ckpt = torch.load(checkpoint, map_location=device)
            self.agent.agent_net.load_state_dict(ckpt["agent_net"])
            self.agent.epsilon = 0.0

        # per-DRLCAV persistent state
        self.hidden = {}            # vid -> GRU hidden
        self.controllers = {}       # vid -> real DRLCAV controller object (for ACC/CACC ua)
        self.prev_lane = {}         # vid -> last lane (for LC counting)
        self.lc_count = {}          # vid -> realized lane changes
        self.human_lc = {}          # vid -> realized human (MOBIL) lane changes
        self.prev_lane_h = {}       # vid -> last lane, human vehicles
        self.prev_accel = {}        # vid -> last accel (for jerk)

    # ---- one SUMO episode --------------------------------------------------------------
    def run_episode(self, horizon_s=60.0):
        # FIX 1: regenerate the route with THIS episode's seed -> randomized placement ->
        # real episode-to-episode variance (the net + sumocfg are unchanged).
        write_route(os.path.dirname(self.sumocfg), self.numLanes, self.num_svs,
                    self.penetration, seed=self.seed, baseline=self.is_baseline)

        sumo_bin = "sumo"          # headless; use "sumo-gui" to watch
        traci.start([sumo_bin, "-c", self.sumocfg,
                     "--step-length", str(self.step_length),
                     "--seed", str(self.seed),
                     "--collision.action", "warn",   # FIDELITY: don't teleport/remove on crash
                     "--collision.mingap-factor", "0",
                     "--no-step-log", "true", "--no-warnings", "true"])

        # metric accumulators — network-level, sampled at 1 Hz, mirroring eval_transfer.run
        steps = 0
        dt_int = self.decision_steps * self.step_length          # ~1.0 s
        ssum = fsum = psum = 0.0; iv = 0                          # speed / flow / platoon sums
        energy_J = dist_m = 0.0                                   # network energy + distance
        jerk_sum = 0.0; jerk_cnt = 0; a_prev = {}                # network |jerk| at 1 s res
        had_col = 0
        cav_ids_seen = set()
        dbg = {"decisions": 0, "right": 0, "keep": 0, "left": 0, "cmd_lc": 0,
               "mask_R_blocked": 0, "mask_L_blocked": 0,
               "side_inrange": 0, "safe_pass": 0, "worth_pass": 0}

        t = 0.0
        first_seen = True
        while t < horizon_s and traci.simulation.getMinExpectedNumber() > 0:
            make_decision = (steps % self.decision_steps == 0)

            # 1) snapshot all vehicles as shims
            ids = traci.vehicle.getIDList()
            shims = {vid: _Shim(vid, self.numLanes).sync_from_traci(vid) for vid in ids}
            controlled = [vid for vid in ids if shims[vid].type == self.treat_type]

            # one-time setup per controlled vehicle (disable SUMO control; create ctrl object)
            for vid in controlled:
                if vid not in self.controllers:
                    self._init_controlled(vid, shims[vid])

            # 2) decide + control each controlled vehicle. BOTH modes use OUR CACC longitudinal
            #    (fair comparison); only the LANE source differs: DRL policy vs MOBIL rule.
            for vid in controlled:
                ego = shims[vid]
                svs = [shims[o] for o in ids if o != vid]

                # ---- LONGITUDINAL (+ MOBIL lane for baseline): reuse the real controller ----
                # _controller_accel syncs state + calls setCommand; for a CAV object setCommand
                # also runs MOBIL and sets .ul (desired lane).
                ua = self._controller_accel(vid, ego, svs, t)
                target_lane = None

                if self.is_baseline:
                    # rule baseline: CACC + lane decision. MOBIL-CAV uses the controller's ul;
                    # C-MOBIL (GREEDY_FOLLOW_CAV=1) uses the cooperative platoon-seek rule.
                    if self._cmobil:
                        ul = self._greedy_lane(self.controllers[vid], svs)
                    else:
                        ul = int(round(getattr(self.controllers[vid], "ul", ego.lane)))
                    if ul != ego.lane:
                        target_lane = int(np.clip(ul - 1, 0, self.numLanes - 1))
                        if make_decision:
                            dbg["decisions"] += 1; dbg["cmd_lc"] += 1
                else:
                    # ---- OBS + POLICY: identical to _microsim.py:724/745 (greedy) ----
                    obs = self.obs_builder.build_observation(
                        ego=ego, svs=svs, tls=self.tls, obs=self.obs, divs=self.divs)
                    if make_decision:
                        m = obs["action_mask"]
                        dbg["decisions"] += 1
                        if m[0] < 0.5: dbg["mask_R_blocked"] += 1
                        if m[2] < 0.5: dbg["mask_L_blocked"] += 1
                        for tl in (ego.lane - 1, ego.lane + 1):
                            if 1 <= tl <= self.numLanes:
                                dbg["side_inrange"] += 1
                                if self.obs_builder._lane_change_safe(ego, svs, tl):
                                    dbg["safe_pass"] += 1
                                if self.obs_builder._lane_change_worth(ego, svs, tl):
                                    dbg["worth_pass"] += 1
                        action_idx, self.hidden[vid] = self.agent.select_action(
                            obs, hidden=self.hidden.get(vid), explore=False)
                        dbg[["right", "keep", "left"][action_idx]] += 1
                        delta = ACTION_TO_LANE_DELTA[action_idx]
                        if delta != 0:
                            dbg["cmd_lc"] += 1
                            target_lane = int(np.clip(ego.lane - 1 + delta, 0, self.numLanes - 1))

                if target_lane is not None:
                    # duration 3 s ~ a realistic LC; keeps the TraCI request active so the
                    # maneuver actually completes (0.1 s expires before the lane switch).
                    traci.vehicle.changeLane(vid, target_lane, 3.0)
                traci.vehicle.setAcceleration(vid, ua, self.step_length)

            # 3) advance SUMO
            traci.simulationStep()
            t += self.step_length
            steps += 1

            # 4a) realized lane-change counting (every step, controlled vehicles)
            for v in traci.vehicle.getIDList():
                vt = VTYPE_TO_VEHTYPE.get(traci.vehicle.getTypeID(v).split("@")[0], VEHTYPE.MOBIL)
                if vt in CONTROLLED:
                    li = traci.vehicle.getLaneIndex(v)
                    if v in self.prev_lane and li != self.prev_lane[v]:
                        self.lc_count[v] = self.lc_count.get(v, 0) + 1
                    self.prev_lane[v] = li
                    cav_ids_seen.add(v)
                elif vt == VEHTYPE.MOBIL:
                    li = traci.vehicle.getLaneIndex(v)
                    if v in self.prev_lane_h and li != self.prev_lane_h[v]:
                        self.human_lc[v] = self.human_lc.get(v, 0) + 1
                    self.prev_lane_h[v] = li

            # collisions (real geometric; safety relaxed)
            if len(traci.simulation.getCollidingVehiclesIDList()) > 0:
                had_col = 1

            # 4b) NETWORK metrics sampled ONCE per decision interval (1 Hz), over ALL vehicles
            if steps % self.decision_steps == 0:
                net = [_Shim(v, self.numLanes).sync_from_traci(v)
                       for v in traci.vehicle.getIDList()]
                if net:
                    vbar = float(np.mean([s.v for s in net]))                 # network speed
                    ssum += vbar
                    fsum += (len(net) / (self.numLanes * ROAD_LEN)) * vbar * 3600.0  # veh/hr/lane
                    cavs = [s for s in net if s.type in CONTROLLED]
                    nc = max(1, len(cavs))
                    psum += sum(self.obs_builder.is_in_platoon(s, [o for o in net if o.id != s.id])
                                for s in cavs) / nc
                    for s in net:                                            # network energy + jerk
                        energy_J += et._veh_power(s.v, s.a, et._front_gap(s, net)) * dt_int
                        dist_m += s.v * dt_int
                        if s.id in a_prev:
                            jerk_sum += abs(s.a - a_prev[s.id]) / dt_int; jerk_cnt += 1
                        a_prev[s.id] = s.a
                    iv += 1

        n_cav = max(1, len(cav_ids_seen))
        res = {
            "lc_per_veh": sum(self.lc_count.values()) / n_cav,
            "human_lc_per_veh": sum(self.human_lc.values()) / max(1, len(self.prev_lane_h)),
            "speed": ssum / max(1, iv),                          # network speed (all veh)
            "platoon": psum / max(1, iv),                        # over controlled CAVs
            "collision": float(had_col),                         # per-episode flag, like microsim
            "throughput": fsum / max(1, iv),                     # veh/hr/lane
            "energy": energy_J / max(dist_m, 1e-6),              # J/m == kJ/km
            "jerk": jerk_sum / max(1, jerk_cnt),                 # m/s^3 (1 s resolution)
        }
        print(f"  [dbg] decisions={dbg['decisions']} actions R/K/L="
              f"{dbg['right']}/{dbg['keep']}/{dbg['left']} cmd_lc={dbg['cmd_lc']} "
              f"realized_lc={sum(self.lc_count.values())} "
              f"mask_blocked R/L={dbg['mask_R_blocked']}/{dbg['mask_L_blocked']} | "
              f"side_inrange={dbg['side_inrange']} safe_pass={dbg['safe_pass']} "
              f"worth_pass={dbg['worth_pass']}")
        traci.close()
        # reset per-episode state
        self.hidden.clear(); self.controllers.clear(); self.prev_lane.clear()
        self.lc_count.clear(); self.prev_accel.clear()
        self.human_lc.clear(); self.prev_lane_h.clear()
        return res

    # ---- helpers -----------------------------------------------------------------------
    def _greedy_lane(self, ctrl, svs, rng=200.0):
        """Cooperative C-MOBIL lane decision (micro 1-indexed lane) for the SUMO rule baseline:
        platoon-seek toward the nearest connected vehicle, in conjunction with MOBIL when
        GREEDY_MOBIL=1. Ported from _microsim._greedy_action; safety via is_target_lane_safe."""
        best, bd = None, rng
        for o in svs:
            if o.type in (VEHTYPE.CAV, VEHTYPE.DRLCAV):
                d = abs(o.s - ctrl.s)
                if d <= bd:
                    bd, best = d, o
        plat = 0
        if best is not None:
            dl = int(round(best.lane)) - int(round(ctrl.lane))
            if dl != 0:
                plat = 1 if dl > 0 else -1
        safe = lambda tl: ctrl.is_target_lane_safe(svs, tl)
        if os.environ.get("GREEDY_MOBIL", "0") != "1":
            if plat != 0 and safe(ctrl.lane + plat):
                return ctrl.lane + plat
            return ctrl.lane
        cfds, cfv, cfi = getFrontVeh(svs, ctrl.x, ctrl.y, ctrl.len, ctrl.theta, ctrl.lane)
        cur_spd = cfv if cfi >= 0 else VD
        cur_gap = cfds if cfi >= 0 else 1e9
        md, bg = 0, 0.0
        for delta in (-1, 1):
            tl = ctrl.lane + delta
            if not safe(tl):
                continue
            tfds, tfv, tfi = getFrontVeh(svs, ctrl.x, ctrl.y, ctrl.len, ctrl.theta, tl)
            ts = tfv if tfi >= 0 else VD
            tg = tfds if tfi >= 0 else 1e9
            if (ts - cur_spd) >= 1.0 or (tg - cur_gap) >= 10.0:
                if (ts - cur_spd) >= bg:
                    bg, md = ts - cur_spd, delta
        if md != 0 and md == plat and safe(ctrl.lane + md):
            return ctrl.lane + md
        return ctrl.lane

    def _init_controlled(self, vid, shim):
        """Disable SUMO's own control for this CAV and create the real controller object:
        DRLCAV (treatment; CACC, lane from policy) or CAV (baseline; CACC + MOBIL lane)."""
        # lc_mode 0 = force commanded changes (collisions possible); a value with the TraCI
        # safety bits set makes SUMO defer/veto a commanded change until the gap is collision-safe.
        traci.vehicle.setLaneChangeMode(vid, self.lc_mode)
        # speedMode 31 = keep SUMO's rear-end safe-speed backstop: our CACC accel still drives,
        # but SUMO prevents an actual rear-end collision (like a real CAV's collision-avoidance
        # overriding the platooning controller in emergencies). Mirrors the microsim intent
        # (controller emergency-braking) and fixes the inflated 0.25 collision rate from mode 0.
        traci.vehicle.setSpeedMode(vid, 31)
        Ctor = CAV if self.is_baseline else DRLCAV
        # active=True enables MOBIL lane-change logic (gated by `self.active` in _agents.py);
        # the microsim builds vehicles with active=useActive=1. Without it the baseline never
        # changes lanes. (Harmless for DRLCAV: its MOBIL `ul` is ignored — lane comes from policy.)
        self.controllers[vid] = Ctor(
            x=shim.x, y=shim.y, s=shim.s, v=shim.v, a=shim.a, theta=0.0,
            id=vid, lane=shim.lane, numLanes=self.numLanes, obs=self.obs, divs=self.divs,
            vd=VD, active=True)
        self.controllers[vid].len = shim.len
        self.hidden[vid] = None
        self.lc_count.setdefault(vid, 0)

    def _controller_accel(self, vid, ego_shim, svs, t):
        """Reuse the project's ACC/CACC: sync the controller object's kinematic state from
        TraCI, set the policy lane command, call setCommand, return its `ua`."""
        c = self.controllers[vid]
        # sync kinematic state
        c.s, c.v, c.a = ego_shim.s, ego_shim.v, ego_shim.a
        c.x, c.y, c.lane, c.l, c.theta = ego_shim.x, ego_shim.y, ego_shim.lane, ego_shim.l, 0.0
        c.len = ego_shim.len
        c.ul = ego_shim.lane          # decide lane change relative to the CURRENT lane each step
        # the lateral command for THIS step is whatever lane we are heading to; longitudinal
        # control only needs the preceding vehicle, which setCommand finds from svs.
        try:
            c.setCommand(svs, self.tls, t, self.step_length)
            ua = float(getattr(c, "ua", 0.0))
        except Exception as e:
            # FIDELITY: if setCommand needs extra attrs, surface it here during smoke-test.
            print(f"[controller] {vid}: {e}", file=sys.stderr)
            ua = 0.0
        return ua


# =======================================================================================
# run(): mirrors eval_transfer.run so results slot into the same CSV / analysis tooling
# =======================================================================================
def run(controller, lanes, num_svs, penetration, num_episodes, checkpoint, device,
        sumocfg, horizon_s=60.0, lc_mode=0):
    ev = SumoEval(checkpoint, lanes, num_svs, penetration, device, sumocfg,
                  controller=controller, lc_mode=lc_mode)
    rows = []
    for ep in range(num_episodes):
        ev.seed = ep                       # per-episode seed -> route regenerated in run_episode
        rows.append(ev.run_episode(horizon_s))
    def ms(key):
        xs = [r[key] for r in rows if not (isinstance(r[key], float) and np.isnan(r[key]))]
        return (float(np.mean(xs)) if xs else float("nan"),
                float(np.std(xs)) if xs else float("nan"))
    res = {
        "controller": controller, "lanes": lanes, "num_svs": num_svs,
        "penetration": penetration if penetration is not None else "ID",
        "episodes": num_episodes,
    }
    for k in ("lc_per_veh", "human_lc_per_veh", "speed", "platoon", "collision", "throughput", "energy", "jerk"):
        res[f"{k}_mean"], res[f"{k}_std"] = ms(k)
    print(f"[SUMO|{controller}|L{lanes}|N{num_svs}|p{res['penetration']}] "
          f"LC/veh {res['lc_per_veh_mean']:.2f} | speed {res['speed_mean']:.2f} | "
          f"platoon {res['platoon_mean']:.3f} | collision {res['collision_mean']:.3f} | "
          f"jerk {res['jerk_mean']:.3f}")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="SUMO/TraCI transfer eval for ego-centric DRLCAV.")
    p.add_argument("--controller", choices=["drlcav", "cav"], default="drlcav")
    p.add_argument("--lanes", type=int, default=3, choices=[2, 3, 4, 5])
    p.add_argument("--num-svs", type=int, default=24)
    p.add_argument("--penetration", type=float, default=None)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--checkpoint", type=str, default="checkpoints/qmix/seed1.pt")
    p.add_argument("--sumocfg", type=str, required=True, help="path to .sumocfg")
    p.add_argument("--horizon", type=float, default=60.0)
    p.add_argument("--lcmode", type=int, default=0, help="SUMO setLaneChangeMode for our CAVs")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    a = p.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    res = run(a.controller, a.lanes, a.num_svs, a.penetration, a.episodes,
              a.checkpoint, dev, a.sumocfg, a.horizon, lc_mode=a.lcmode)
    if a.out:
        et.append_csv(a.out, res)   # SAME CSV format as eval_transfer


# =======================================================================================
# SMOKE-TEST RECIPE (run on Rivanna, where SUMO + the policy live):
#   1. module load sumo            # or conda install -c conda-forge sumo ; export SUMO_HOME
#   2. build a straight N-lane net + route with the 3 vTypes (drlcav/cav/human). Minimal:
#        nodes.nod.xml:  two nodes A(0,0) B(2000,0)
#        edges.edg.xml:  edge A->B numLanes="3" speed="35"
#        netconvert --node-files nodes.nod.xml --edge-files edges.edg.xml -o road.net.xml
#        route.rou.xml:  <vType id="human" .../> <vType id="drlcav" .../> + flows so that
#                        floor(num_svs*penetration) vehicles are type drlcav (match microsim).
#        road.sumocfg:   <input><net-file>road.net.xml</net-file>
#                        <route-files>route.rou.xml</route-files></input>
#   3. python src/sumo_eval.py --checkpoint checkpoints/qmix/seed1.pt \
#            --lanes 3 --num-svs 24 --penetration 0.25 --episodes 2 --sumocfg road.sumocfg
#   4. Then run the baseline IN SUMO too (--controller cav, or a SUMO-LC2013 vType) and
#      compare DRLCAV vs baseline — that ranking is the result, not absolute values.
#
# OPEN FIDELITY ITEMS (resolve during smoke-test):
#   - DRLCAVAgent ctor kwargs / load path must match how eval_transfer loads the net.
#   - DRLCAV ctor signature in _init_drlcav (extra required args?).
#   - changeLane vs changeLaneRelative behavior under lcMode=0 (does the commanded move
#     actually execute? may need traci.vehicle.changeLaneRelative).
#   - energy/throughput formulas (port from microsim/_logging for comparability).
#   - vehicle injection so penetration count = floor(num_svs*rate), matching the microsim.
# =======================================================================================
