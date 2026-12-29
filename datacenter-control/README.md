# Data Center Control AI

Coordinated control prototype for data-center compute (autoscaling, power caps), cooling (PUE optimization, free cooling), and power systems (PDU/UPS/BESS). Pure Python 3.10+ standard library.

> **Safety notice**
> Simulation, digital-twin verification, and DCIM/BMS advisory use only. Do not connect directly to production PDU breakers, CRAC/HVAC, UPS, or server power management.

## Features

- Safety interlocks: thermal-runaway prevention, graceful drain on outage with low UPS, stale/NaN failsafe cooling, emergency stop and manual override
- PDU power-budget protection: battery peak shaving, batch-job throttling, power caps
- Autoscaling by CPU utilization and P99 latency SLA with cooldown
- PUE and cooling optimization: free-cooling economizer, ASHRAE-based supply-temperature adjustment, fan cube-law optimization
- Coupled simulator with baseline-vs-adaptive benchmark; scenarios: normal, traffic spike, heatwave, power outage, sensor fault
- JSONL audit log and CLI: `decide` / `simulate` / `compare` / `batch` / `validate-config`

## Quick start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m datacenter_control_ai.cli compare --scenario normal --duration 240
```

License: Apache-2.0 (see repository root LICENSE, NOTICE, DISCLAIMER).
