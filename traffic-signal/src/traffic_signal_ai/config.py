"""Configuration schema, presets, and strict validation for Traffic Signal AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IntersectionConfig:
    """Validated timing, safety, and optimization weights for an intersection."""

    name: str = "standard-4way"

    # Hard safety timings (seconds)
    min_green_s: float = 10.0
    max_green_s: float = 55.0
    yellow_s: float = 3.0
    all_red_s: float = 2.0
    ped_min_walk_s: float = 12.0
    ped_clearance_s: float = 6.0
    starvation_max_wait_s: float = 95.0

    # Fixed-time baseline / fallback timings
    fixed_ns_green_s: float = 30.0
    fixed_ew_green_s: float = 30.0

    # Scramble pedestrian phase settings
    enable_ped_scramble: bool = False
    scramble_trigger_peds: int = 20
    scramble_trigger_wait_s: float = 45.0
    scramble_green_s: float = 20.0

    # Left-turn arrow phase settings
    enable_left_turn_phases: bool = False

    # Adaptive Max-Pressure + Queue/Aging weights
    weight_queue: float = 1.0
    weight_arrival: float = 4.0
    weight_wait_age: float = 0.25
    weight_downstream_spillback: float = 18.0
    weight_pedestrian: float = 0.65
    weight_transit_priority: float = 14.0
    switching_penalty: float = 8.0
    min_switch_margin: float = 4.0

    # Spillback threshold (0..1)
    spillback_occupancy_threshold: float = 0.85

    # Emergency vehicle preemption (EVP)
    evp_enabled: bool = True
    evp_max_eta_s: float = 45.0

    # Telemetry & watchdog
    max_telemetry_age_s: float = 5.0
    max_plausible_queue_veh: float = 250.0
    fallback_on_sensor_fault: str = "fixed_time"  # "fixed_time" or "flash_failsafe"

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not (3.0 <= self.min_green_s < self.max_green_s):
            errors.append("min_green_s must be >= 3.0 and < max_green_s.")
        if self.yellow_s < 2.0 or self.all_red_s < 1.0:
            errors.append("yellow_s must be >= 2.0 and all_red_s must be >= 1.0 for safe clearance.")
        if self.starvation_max_wait_s <= self.max_green_s:
            errors.append("starvation_max_wait_s must be > max_green_s.")
        if self.fixed_ns_green_s < self.min_green_s or self.fixed_ew_green_s < self.min_green_s:
            errors.append("fixed green durations must be >= min_green_s.")
        if self.ped_min_walk_s < 5.0 or self.ped_clearance_s < 2.0:
            errors.append("ped_min_walk_s >= 5.0 and ped_clearance_s >= 2.0 required.")
        if not (0.5 <= self.spillback_occupancy_threshold <= 1.0):
            errors.append("spillback_occupancy_threshold must be in [0.5, 1.0].")
        if self.max_telemetry_age_s <= 0 or self.max_plausible_queue_veh <= 0:
            errors.append("Watchdog limits must be > 0.")
        if self.fallback_on_sensor_fault not in ("fixed_time", "flash_failsafe"):
            errors.append("fallback_on_sensor_fault must be 'fixed_time' or 'flash_failsafe'.")
        return errors

    def ensure_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid IntersectionConfig: " + "; ".join(errors))

    @classmethod
    def standard_4way(cls) -> IntersectionConfig:
        return cls()

    @classmethod
    def scramble_crossing(cls) -> IntersectionConfig:
        return cls(
            name="scramble-crossing",
            enable_ped_scramble=True,
            scramble_trigger_peds=18,
            scramble_trigger_wait_s=40.0,
            scramble_green_s=22.0,
            weight_pedestrian=1.1,
            max_green_s=50.0,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IntersectionConfig:
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.ensure_valid()
        return cfg

    @classmethod
    def from_json_file(cls, path: str | Path) -> IntersectionConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Config JSON must be an object.")
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
