# Data Center Control AI v2

Coordinated control prototype for data-center compute (autoscaling, power caps), cooling (PUE optimization, free cooling), and power systems (PDU/UPS/BESS), now with online demand/thermal forecasting and a Q-learning cooling agent. Pure Python 3.10+ standard library.

> **Safety notice**
> Simulation, digital-twin verification, and DCIM/BMS advisory use only. Do not connect directly to production PDU breakers, CRAC/HVAC, UPS, or server power management.

## Features

- Safety interlocks: thermal-runaway prevention, graceful drain on outage with low UPS, stale/NaN failsafe cooling, emergency stop and manual override
- PDU power-budget protection, autoscaling by CPU and P99 latency, PUE and cooling optimization
- Coupled simulator with baseline-vs-adaptive benchmark; five scenarios
- v2: online demand/thermal forecaster and Q-learning agent with a pretrained model in `models/`
- JSONL audit log and CLI: `decide` / `simulate` / `compare` / `batch` / `validate-config`

## Quick start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

License: Apache-2.0 (see repository root LICENSE, NOTICE, DISCLAIMER).
