# Power Control AI v2

A deterministic control kernel for power plants and substations, as a simulation and advisory package, now with online load forecasting and a Q-learning agent. Pure Python 3.10+ standard library, no external dependencies.

> **Safety notice**
> Simulation, hardware-in-the-loop verification, and operator advisory use only. No protection-relay or safety certification; never use for direct control of real grid equipment.

## Features

- 50 Hz / 60 Hz configuration presets with validation
- Safety interlocks: emergency stop, manual override, NaN/Inf and stale-data checks, physical plausibility, RoCoF watch
- Primary droop plus secondary PI frequency control with anti-windup, deadband, and ramp limits
- Battery fast frequency response, multi-unit proportional dispatch, reactive-power and OLTC voltage control
- Staged under-frequency load shedding and staged restoration
- Swing-equation closed-loop simulator, structured audit log, CLI
- v2: online load forecaster (LMS/trend) and Q-learning agent with a pretrained model in `models/`

## Related kernels in this repository

- [datacenter-control/](datacenter-control/) -- data-center compute, cooling, and power coordination (v2, with forecasting and Q-learning)
- [traffic-signal/](traffic-signal/) -- adaptive traffic-signal control with safety interlocks (v2, with forecasting and Q-learning)

## Quick start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## License

Apache-2.0. See LICENSE, NOTICE, and DISCLAIMER.

## Maintenance Status & Disclaimer

This repository is published as-is for archival and reference purposes only. It is not actively maintained and no future updates are planned. Issues and pull requests are not accepted. The code and documentation include AI-generated content, and real-world physical behaviour and safety constraints are unverified. No warranty of any kind; use, modification, and redistribution are at your own risk. You may fork the repository and continue development independently. Licensed under the Apache License 2.0.
