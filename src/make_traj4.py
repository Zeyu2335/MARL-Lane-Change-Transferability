"""Dump ONE matched episode (controller via env) for the 4-panel trajectory figure.
Run once per controller in a fresh process to avoid cross-run state. Same seed -> identical spawn."""
import os, random
import numpy as np
import torch
import eval_transfer as et
from _constants import RANDSEED

XRTK = np.linspace(0, 3000, 2); YRTK = np.linspace(0, 0, 2)
PEN = float(os.environ.get("TRAJ_PEN", "0.4"))
SEED = int(os.environ.get("TRAJ_SEED", str(RANDSEED)))
CTRL = os.environ["TRAJ_CTRL"]              # drlcav | cav
OUT = os.environ["TRAJ_OUT"]
CKPT = os.environ.get("TRAJ_CKPT", "")

def mk_args():
    a = et.build_args(); a.geometry = et.GEOM[3]; a.numSvs = 24; a.cavRate = PEN
    return a

device = torch.device("cpu")
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)
rl_agent = None
if CTRL == "drlcav":
    warm = et.simulation(mk_args(), XRTK, YRTK, CAVtype=3, filename="/tmp/tj_warm.csv", rl_agent=None)
    rl_agent = et.build_agent(warm, device)
    ck = torch.load(CKPT, map_location=device)
    rl_agent.agent_net.load_state_dict(ck["agent_net"]); rl_agent.epsilon = 0.0
np.random.seed(SEED); random.seed(SEED)             # re-seed -> identical spawn
cav_type = 3 if CTRL == "drlcav" else 1
sim = et.simulation(mk_args(), XRTK, YRTK, CAVtype=cav_type, filename=OUT, rl_agent=rl_agent, explore=False)
sim.explore = False
sim.enable_logging = True
et.configure_humans(sim, "baseline")
dis = sim.decision_interval_steps
done = False
step = 0
MAXI = int(os.environ.get("TRAJ_MAXI", "120"))   # cap: episode is ~80 decision intervals (TEND=80s)
import sys
while not done and step < MAXI:
    _, done = et.run_one_decision_interval(sim, decision_interval_steps=dis)
    if getattr(sim, "done", False):
        done = True
    step += 1
    if step % 10 == 0:
        print("  step", step, "done", done, flush=True, file=sys.stderr)
sim.logger.save()
print("wrote", OUT, "| ctrl", CTRL, "| pen", PEN, "| steps", step, "| done", done)
