# Traffic Signal AI v2

Adaptive traffic-signal control kernel and simulator for four-way urban intersections and arterial corridors, with deterministic safety interlocks, now with online arrival-rate forecasting and a Q-learning signal agent. Pure Python 3.10+ standard library.

> **Safety notice**
> Simulation, hardware-in-the-loop verification, and traffic-management advisory use only. Do not connect directly to real road signal controllers.

## Features

- Safety interlocks: mandatory YELLOW then ALL_RED clearance, minimum and maximum green locks, sensor-fault watchdog failsafe, emergency flash and manual override
- Adaptive max-pressure control, emergency-vehicle preemption, bus priority, anti-starvation, scramble mode, corridor green-wave coordination
- Simulator with fixed-time vs adaptive benchmark; seven scenarios
- v2: online arrival-rate forecaster and Q-learning agent with a pretrained model in `models/`
- JSONL audit log and CLI: `decide` / `simulate` / `compare` / `batch` / `validate-config`

## Quick start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

License: Apache-2.0 (see repository root LICENSE, NOTICE, DISCLAIMER).
