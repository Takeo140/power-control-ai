"""Backward-compatible wrapper preserving the original prototype API.

For full features (config presets, safety interlocks, audit logging, dynamic
simulation, CLI), import from ``power_control_ai`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from power_control_ai import GridConfig, GridState
from power_control_ai import PowerControlAI as _CorePowerControlAI


@dataclass
class State:
    freq_hz: float = 50.0
    voltage_pu: float = 1.0
    load_mw: float = 800.0
    gen_mw: float = 800.0


class PowerControlAI:
    """Thin dict-returning wrapper around ``power_control_ai.PowerControlAI``."""

    F_LOW, F_HIGH = 49.8, 50.2
    V_LOW, V_HIGH = 0.95, 1.05

    def __init__(self, config: GridConfig | None = None) -> None:
        self._core = _CorePowerControlAI(config=config or GridConfig.default_50hz())

    def decide(self, s: State) -> dict:
        gs = GridState(
            freq_hz=s.freq_hz,
            voltage_pu=s.voltage_pu,
            load_mw=s.load_mw,
            gen_mw=s.gen_mw,
        )
        decision = self._core.decide(gs)
        return {
            "state": dict(s.__dict__),
            "severity": decision.severity.value,
            "actions": [a.to_dict() for a in decision.actions],
            "warnings": list(decision.warnings),
            "alerts": list(decision.alerts),
        }


if __name__ == "__main__":
    ai = PowerControlAI()
    for sample in [
        State(),
        State(freq_hz=49.6, load_mw=900),
        State(voltage_pu=1.08, load_mw=1100),
    ]:
        print(ai.decide(sample))
