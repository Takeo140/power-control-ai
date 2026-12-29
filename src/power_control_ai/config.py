"""Configuration schema, presets (50Hz / 60Hz), and strict validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GridConfig:
    """Validated operational parameters for the control kernel."""

    name: str = "default-50hz"
    nominal_freq_hz: float = 50.0
    nominal_voltage_pu: float = 1.0

    # Frequency bands (relative to nominal_freq_hz)
    freq_deadband_hz: float = 0.03
    freq_normal_band_hz: float = 0.20
    freq_warning_band_hz: float = 0.50
    freq_critical_band_hz: float = 1.00
    freq_plausible_min_hz: float = 45.0
    freq_plausible_max_hz: float = 55.0
    max_rocof_hz_per_s: float = 2.0

    # Voltage bands (pu)
    voltage_deadband_pu: float = 0.01
    voltage_low_pu: float = 0.95
    voltage_high_pu: float = 1.05
    voltage_critical_low_pu: float = 0.90
    voltage_critical_high_pu: float = 1.10
    voltage_plausible_min_pu: float = 0.50
    voltage_plausible_max_pu: float = 1.50
    voltage_hysteresis_pu: float = 0.015

    # Active power & thermal limits (MW)
    rated_capacity_mw: float = 1000.0
    overload_warning_mw: float = 950.0
    overload_limit_mw: float = 1000.0
    overload_critical_mw: float = 1100.0
    imbalance_deadband_mw: float = 10.0
    load_restore_margin_mw: float = 60.0
    min_gen_mw: float = 200.0
    max_gen_mw: float = 1200.0

    # Primary droop & secondary PI control
    droop_mw_per_hz: float = 400.0  # e.g., 5% droop on 1000 MW @ 50 Hz = 400 MW/Hz
    pi_kp: float = 0.65
    pi_ki: float = 0.12
    pi_integral_limit_mw: float = 150.0
    default_dt_s: float = 1.0
    max_step_mw: float = 100.0
    max_ramp_mw_per_s: float = 15.0

    # OLTC tap changer & reactive power (VAR)
    tap_min: int = -8
    tap_max: int = 8
    tap_cooldown_s: float = 10.0
    reactive_gain_mvar_per_pu: float = 800.0
    max_reactive_mvar: float = 200.0

    # Optional BESS fast frequency support
    bess_enabled: bool = True
    bess_max_mw: float = 50.0
    bess_min_soc_pct: float = 15.0
    bess_max_soc_pct: float = 90.0
    bess_trigger_hz: float = 0.15

    # Telemetry & safety watchdog
    max_telemetry_age_s: float = 5.0
    max_freq_jump_per_s: float = 3.0
    max_voltage_jump_per_s: float = 0.35
    max_shed_step_mw: float = 150.0
    critical_shed_ratio: float = 0.50

    def validate(self) -> list[str]:
        """Return a list of validation error strings (empty if valid)."""
        errors: list[str] = []
        if not (self.nominal_freq_hz in (50.0, 60.0) or 45.0 <= self.nominal_freq_hz <= 65.0):
            errors.append("nominal_freq_hz must be between 45 and 65 Hz.")
        if not (0.0 <= self.freq_deadband_hz < self.freq_normal_band_hz):
            errors.append("freq_deadband_hz must be >= 0 and < freq_normal_band_hz.")
        if not (self.freq_normal_band_hz < self.freq_warning_band_hz < self.freq_critical_band_hz):
            errors.append("Frequency bands must satisfy normal < warning < critical.")
        if not (self.freq_plausible_min_hz < self.nominal_freq_hz < self.freq_plausible_max_hz):
            errors.append("nominal_freq_hz must lie strictly inside plausible frequency bounds.")

        if not (
            self.voltage_plausible_min_pu
            < self.voltage_critical_low_pu
            < self.voltage_low_pu
            < self.nominal_voltage_pu
            < self.voltage_high_pu
            < self.voltage_critical_high_pu
            < self.voltage_plausible_max_pu
        ):
            errors.append("Voltage bands must be strictly ordered.")

        if not (0.0 < self.min_gen_mw < self.max_gen_mw):
            errors.append("min_gen_mw must be > 0 and < max_gen_mw.")
        if not (0.0 < self.overload_warning_mw <= self.overload_limit_mw <= self.overload_critical_mw):
            errors.append("Overload thresholds must satisfy 0 < warning <= limit <= critical.")
        if self.droop_mw_per_hz < 0 or self.pi_kp < 0 or self.pi_ki < 0:
            errors.append("Control gains (droop, pi_kp, pi_ki) must be non-negative.")
        if self.max_step_mw <= 0 or self.max_ramp_mw_per_s <= 0 or self.default_dt_s <= 0:
            errors.append("max_step_mw, max_ramp_mw_per_s, and default_dt_s must be > 0.")
        if self.tap_min >= self.tap_max:
            errors.append("tap_min must be < tap_max.")
        if self.tap_cooldown_s < 0:
            errors.append("tap_cooldown_s must be >= 0.")
        if not (0.0 <= self.bess_min_soc_pct < self.bess_max_soc_pct <= 100.0):
            errors.append("BESS SoC bounds must satisfy 0 <= min < max <= 100.")
        if self.max_telemetry_age_s <= 0:
            errors.append("max_telemetry_age_s must be > 0.")
        return errors

    def ensure_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid GridConfig: " + "; ".join(errors))

    @classmethod
    def default_50hz(cls) -> GridConfig:
        return cls()

    @classmethod
    def japan_60hz(cls) -> GridConfig:
        return cls(
            name="japan-60hz",
            nominal_freq_hz=60.0,
            freq_plausible_min_hz=55.0,
            freq_plausible_max_hz=65.0,
            droop_mw_per_hz=333.3,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GridConfig:
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.ensure_valid()
        return cfg

    @classmethod
    def from_json_file(cls, path: str | Path) -> GridConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Configuration JSON must be an object.")
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json_file(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
