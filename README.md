# Power Control AI

A deterministic control kernel for power plants and substations, as a simulation and advisory package. Pure Python 3.10+ standard library, no external dependencies.

> **Safety notice**
> This software is for simulation, hardware-in-the-loop verification, and operator advisory use only. It has no IEC/IEEE protection-relay or safety certification and must never be used for direct control of a real grid or real equipment.

## Features

- Grid configuration with JSON loading, validation, and 50 Hz / 60 Hz presets
- Safety interlocks: emergency stop, manual override, NaN/Inf and stale-data checks, physical plausibility, RoCoF warning
- Frequency control: primary droop plus secondary PI (AGC-like) with anti-windup, deadband, and ramp limits
- Battery storage (BESS) fast frequency response within state-of-charge limits
- Multi-unit generation dispatch by headroom and ramp limits
- Voltage control: continuous reactive power (Q/VAR) plus OLTC tap with hysteresis and cooldown
- Staged under-frequency load shedding and staged restoration
- Closed-loop swing-equation simulator (normal, load step, generator trip, voltage sag, overload, sensor fault)
- Structured JSONL audit log with decision IDs and interlock history
- CLI: `decide` / `simulate` / `batch` / `validate-config`

## Quick start

```bash
python3 -m unittest discover -s tests -v
python3 power_ai.py
PYTHONPATH=src python3 -m power_control_ai.cli decide --help
```

## Related kernels in this repository

- [datacenter-control/](datacenter-control/) -- data-center compute, cooling, and power coordination
- [traffic-signal/](traffic-signal/) -- adaptive traffic-signal control with safety interlocks

## License

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [DISCLAIMER](DISCLAIMER).

## Maintenance Status & Disclaimer

This repository is published as-is for archival and reference purposes only. It is not actively maintained, and no future updates are planned. Issues and Pull Requests are not accepted; bug reports, feature requests, and pull requests will not be reviewed or merged. The code and documentation include AI-generated content, and real-world physical behavior and safety constraints are unverified. No warranty is provided; use, modification, and redistribution are at your own risk. You may fork this repository and continue development independently. Licensed under the Apache License 2.0.
