# Transferability of MARL-Based Cooperative Lane-Change Strategies for Platooning

Official code, trained models, and result data for the paper

> **Transferability of MARL-Based Cooperative Lane-Change Strategies for Platooning Across
> Diverse Traffic Conditions and Simulators**

Connected automated vehicles (CAVs) learn cooperative lane-change decisions that form and
keep platoons in mixed traffic with human-driven vehicles. The repository contains three
cooperative MARL learners that share one network and differ only in credit assignment:
**IQL**, **VDN**, and **QMIX**. They are evaluated against two rule baselines, **MOBIL** and
the cooperative **C-MOBIL**, along two transfer axes:

1. **Zero-shot out-of-distribution (OOD) generalization** in a custom Python
   microsimulator: unseen driver populations, lane counts, traffic volumes, market
   penetration rates, and compound-stress conditions.
2. **Cross-simulator transfer** of the frozen policies to **SUMO** through a TraCI bridge.
   SUMO's LC2013 lane-change model replaces MOBIL for the human drivers.

## Repository structure

```
├── src/                      simulation, training and evaluation code
│   ├── _constants.py, _sensor.py, _dynamics.py, _input.py, _agents.py
│   ├── _microsim.py          microsimulator (IDM/MOBIL humans, CACC/ACC CAVs, safety shield)
│   ├── _qmix_network.py      per-agent CNN-GRU Q-network and QMIX mixer
│   ├── _drl_agent.py         learner: replay buffer, IQL / VDN / QMIX updates
│   ├── train.py              training
│   ├── eval_transfer.py      microsimulator evaluation of one traffic configuration
│   ├── eval_sweep.py         microsimulator OOD battery (16 conditions + reference)
│   ├── sweep_human_lc.py     sweep of human MOBIL parameters (a_th, b_safe)
│   ├── make_traj4.py         trajectory dump for the space-time figure
│   ├── make_scenario.py      SUMO network / route / config generator
│   ├── sumo_eval.py          SUMO (TraCI) evaluation of learned or rule CAVs
│   └── sumo_ood.py           SUMO OOD battery
├── checkpoints/              trained models
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/Zeyu2335/MARL-Lane-Change-Transferability.git
cd MARL-Lane-Change-Transferability
pip install -r requirements.txt
```

Tested with Python 3.9, PyTorch 2.8, NumPy 2.0, SciPy 1.13 and Matplotlib 3.9. A GPU is
recommended for training; evaluation runs on CPU.

The SUMO experiments additionally require [SUMO](https://eclipse.dev/sumo/) 1.25, with
`sumo` and `netconvert` on `PATH` and `SUMO_HOME` set.

## Setup

Run all commands from the repository root with the following environment, which every
experiment in the paper uses:

```bash
export PYTHONPATH=$(pwd)/src
export CONT_PERCEPTION=1 LANE_TOL=0.9 USE_WORTH_GATE=0 MPLBACKEND=Agg
export PYTHONPATH=$SUMO_HOME/tools:$PYTHONPATH     # SUMO experiments only
```

## Trained models

| Path | Model |
|---|---|
| `checkpoints/{iql,vdn,qmix}/seed{1,2,3}.pt` | IQL / VDN / QMIX, three seeds each (episode 2000). Used for all reported results. |
| `checkpoints/qmix/seed1_ep400.pt` | QMIX, episode 400. Baseline arm of the domain-randomization SUMO comparison. |
| `checkpoints/qmix_dr_athr/ep2000.pt` | QMIX trained with domain randomization over the human incentive threshold a_th |
| `checkpoints/qmix_dr_bsafe/ep3700.pt` | QMIX trained with domain randomization over the human safe deceleration b_safe |

Seeds 1, 2 and 3 correspond to `--seed 20` (the default), `--seed 2` and `--seed 3`.

## Controllers

| Controller | Evaluation flags |
|---|---|
| IQL / VDN / QMIX | `--controller drlcav --checkpoint checkpoints/<method>/seed<k>.pt` |
| MOBIL | `--controller cav` |
| C-MOBIL | `--controller drlcav` with `GREEDY_FOLLOW_CAV=1 GREEDY_MOBIL=1` (the rule overrides the network's actions) |

All controllers share the same CACC/ACC longitudinal law. Only the lane-change decision
differs between them.

## Quick start

Evaluate the trained QMIX policy at the in-distribution setting (3 lanes, 24 vehicles,
25% CAV penetration):

```bash
USE_LC_ARBITER=1 python src/eval_transfer.py --controller drlcav \
    --checkpoint checkpoints/qmix/seed1.pt --penetration 0.25 --episodes 100
```

The script reports the platoon rate, lane changes per vehicle, mean speed, collision rate,
flow, energy and jerk.

## Notes

- All checkpoint files use the same format whatever the learner. For IQL and VDN the
  `mixer` entry is unused.

## License

Released under the MIT License. See `LICENSE`.
