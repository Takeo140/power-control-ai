"""Configuration schema, presets (hyperscale / edge room), and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataCenterConfig:
    """Validated operational parameters for compute, thermal, and power control."""

    name: str = "hyperscale-dc"

    # Compute autoscaling & SLA
    min_active_nodes: int = 20
    cpu_scale_up_pct: float = 72.0
    cpu_scale_down_pct: float = 38.0
    sla_latency_target_ms: float = 80.0
    sla_latency_critical_ms: float = 150.0
    scale_step_max_nodes: int = 12
    scale_cooldown_s: float = 10.0

    # Thermal & HVAC / CRAC (ASHRAE-inspired safe operating envelopes)
    target_inlet_temp_c: float = 22.0
    inlet_temp_min_c: float = 18.0
    inlet_temp_max_c: float = 27.0
    rack_temp_warning_c: float = 32.0
    rack_temp_critical_c: float = 38.0
    crac_setpoint_min_c: float = 16.0
    crac_setpoint_max_c: float = 26.0
    fan_speed_min_pct: float = 30.0
    fan_speed_max_pct: float = 100.0
    free_cooling_ambient_max_c: float = 16.5
    free_cooling_hysteresis_c: float = 1.5

    # Power & PDU / UPS / BESS
    power_warning_ratio: float = 0.85
    power_cap_ratio: float = 0.92
    power_critical_ratio: float = 0.97
    ups_low_soc_pct: float = 40.0
    ups_critical_soc_pct: float = 20.0
    bess_min_soc_pct: float = 15.0
    bess_max_peak_shave_kw: float = 80.0

    # Telemetry watchdog
    max_telemetry_age_s: float = 5.0
    temp_plausible_min_c: float = -10.0
    temp_plausible_max_c: float = 80.0

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.min_active_nodes < 1:
            errors.append("min_active_nodes must be >= 1.")
        if not (0.0 < self.cpu_scale_down_pct < self.cpu_scale_up_pct < 100.0):
            errors.append("CPU thresholds must satisfy 0 < down < up < 100.")
        if not (0.0 < self.sla_latency_target_ms < self.sla_latency_critical_ms):
            errors.append("SLA latency thresholds must satisfy 0 < target < critical.")
        if self.scale_step_max_nodes < 1 or self.scale_cooldown_s < 0:
            errors.append("scale_step_max_nodes >= 1 and scale_cooldown_s >= 0 required.")
        if not (
            self.inlet_temp_min_c <= self.target_inlet_temp_c <= self.inlet_temp_max_c
            < self.rack_temp_warning_c < self.rack_temp_critical_c
        ):
            errors.append("Thermal thresholds must be strictly ordered.")
        if not (self.crac_setpoint_min_c < self.crac_setpoint_max_c):
            errors.append("crac_setpoint_min_c must be < crac_setpoint_max_c.")
        if not (0.0 <= self.fan_speed_min_pct < self.fan_speed_max_pct <= 100.0):
            errors.append("Fan speed bounds must satisfy 0 <= min < max <= 100.")
        if not (0.5 < self.power_warning_ratio < self.power_cap_ratio < self.power_critical_ratio <= 1.0):
            errors.append("Power ratios must satisfy 0.5 < warning < cap < critical <= 1.0.")
        if not (0.0 < self.ups_critical_soc_pct < self.ups_low_soc_pct < 100.0):
            errors.append("UPS SoC thresholds must satisfy 0 < critical < low < 100.")
        if self.max_telemetry_age_s <= 0:
            errors.append("max_telemetry_age_s must be > 0.")
        return errors

    def ensure_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid DataCenterConfig: " + "; ".join(errors))

    @classmethod
    def hyperscale_dc(cls) -> DataCenterConfig:
        return cls()

    @classmethod
    def edge_room(cls) -> DataCenterConfig:
        return cls(
            name="edge-room",
            min_active_nodes=4,
            scale_step_max_nodes=4,
            scale_cooldown_s=8.0,
            target_inlet_temp_c=23.0,
            rack_temp_warning_c=31.0,
            rack_temp_critical_c=36.0,
            free_cooling_ambient_max_c=15.0,
            bess_max_peak_shave_kw=25.0,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataCenterConfig:
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.ensure_valid()
        return cfg

    @classmethod
    def from_json_file(cls, path: str | Path) -> DataCenterConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Config JSON must be an object.")
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
