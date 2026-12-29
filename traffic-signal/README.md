# Traffic Signal AI

Adaptive traffic-signal control kernel and simulator for four-way urban intersections and arterial corridors, with deterministic safety interlocks. Pure Python 3.10+ standard library.

> **Safety notice**
> Simulation, hardware-in-the-loop verification, and traffic-management advisory use only. Do not connect directly to real road signal controllers.

## Features

- Safety interlocks: mandatory YELLOW then ALL_RED clearance (no direct green-to-green jump), minimum and maximum green locks, sensor-fault watchdog with fixed-time or flashing failsafe, emergency flash and manual override
- Adaptive control: max-pressure with waiting-time aging, emergency-vehicle preemption, bus priority, anti-starvation, scramble-crossing mode, corridor green-wave coordination
- Urban traffic simulator with fixed-time vs adaptive benchmark; seven scenarios including morning rush, emergency vehicle, sensor fault, and accident blockage
- JSONL audit log and CLI: `decide` / `simulate` / `compare` / `batch` / `validate-config`

## Quick start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m traffic_signal_ai.cli compare --scenario morning_rush --duration 300
```

License: Apache-2.0 (see repository root LICENSE, NOTICE, DISCLAIMER).
