"""Typed domain models for grid telemetry, control actions, and decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any
import uuid


class Severity(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    FAULT = "fault"


class TelemetryStatus(str, Enum):
    OK = "ok"
    STALE = "stale"
    BAD_QUALITY = "bad_quality"
    SIMULATED = "simulated"


class ActionType(str, Enum):
    HOLD = "hold"
    SAFE_HOLD = "safe_hold"
    INCREASE_GENERATION = "increase_generation"
    DECREASE_GENERATION = "decrease_generation"
    DISPATCH_BESS = "dispatch_bess"
    CHARGE_BESS = "charge_bess"
    RAISE_TAP = "raise_tap"
    LOWER_TAP = "lower_tap"
    INJECT_REACTIVE = "inject_reactive_mvar"
    ABSORB_REACTIVE = "absorb_reactive_mvar"
    SHED_NONCRITICAL_LOAD = "shed_noncritical_load"
    SHED_CRITICAL_LOAD = "shed_critical_load"
    RESTORE_LOAD = "restore_load"
    EMERGENCY_TRIP_ALERT = "emergency_trip_alert"
    OPERATOR_ALERT = "operator_alert"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class GeneratorUnit:
    """Represents a controllable generation unit for proportional/reserve dispatch."""

    unit_id: str
    min_mw: float
    max_mw: float
    current_mw: float
    max_ramp_mw_per_s: float = 5.0
    available: bool = True

    def headroom_up(self) -> float:
        if not self.available:
            return 0.0
        return max(0.0, self.max_mw - self.current_mw)

    def headroom_down(self) -> float:
        if not self.available:
            return 0.0
        return max(0.0, self.current_mw - self.min_mw)


@dataclass(frozen=True)
class GridState:
    """Snapshot of power plant / substation telemetry."""

    freq_hz: float = 50.0
    voltage_pu: float = 1.0
    load_mw: float = 800.0
    gen_mw: float = 800.0
    reactive_mvar: float = 0.0
    tap_position: int = 0
    noncritical_shed_mw: float = 0.0
    critical_shed_mw: float = 0.0
    bess_soc_pct: float | None = None
    bess_power_mw: float = 0.0
    timestamp_s: float = 0.0
    telemetry_age_s: float = 0.0
    telemetry_status: TelemetryStatus = TelemetryStatus.OK
    operator_override: bool = False
    estop_active: bool = False
    units: tuple[GeneratorUnit, ...] = ()

    def numeric_fields(self) -> dict[str, float]:
        fields = {
            "freq_hz": self.freq_hz,
            "voltage_pu": self.voltage_pu,
            "load_mw": self.load_mw,
            "gen_mw": self.gen_mw,
            "reactive_mvar": self.reactive_mvar,
            "noncritical_shed_mw": self.noncritical_shed_mw,
            "critical_shed_mw": self.critical_shed_mw,
            "bess_power_mw": self.bess_power_mw,
            "timestamp_s": self.timestamp_s,
            "telemetry_age_s": self.telemetry_age_s,
        }
        if self.bess_soc_pct is not None:
            fields["bess_soc_pct"] = self.bess_soc_pct
        return fields

    def has_non_finite(self) -> list[str]:
        return [
            name
            for name, value in self.numeric_fields().items()
            if not math.isfinite(value)
        ]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["telemetry_status"] = self.telemetry_status.value
        data["units"] = [asdict(u) for u in self.units]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GridState:
        raw_units = data.get("units", ()) or ()
        units = tuple(GeneratorUnit(**u) if isinstance(u, dict) else u for u in raw_units)
        raw_status = data.get("telemetry_status", TelemetryStatus.OK)
        status = (
            raw_status
            if isinstance(raw_status, TelemetryStatus)
            else TelemetryStatus(raw_status)
        )
        return cls(
            freq_hz=float(data.get("freq_hz", 50.0)),
            voltage_pu=float(data.get("voltage_pu", 1.0)),
            load_mw=float(data.get("load_mw", 800.0)),
            gen_mw=float(data.get("gen_mw", 800.0)),
            reactive_mvar=float(data.get("reactive_mvar", 0.0)),
            tap_position=int(data.get("tap_position", 0)),
            noncritical_shed_mw=float(data.get("noncritical_shed_mw", 0.0)),
            critical_shed_mw=float(data.get("critical_shed_mw", 0.0)),
            bess_soc_pct=(
                None if data.get("bess_soc_pct") is None else float(data["bess_soc_pct"])
            ),
            bess_power_mw=float(data.get("bess_power_mw", 0.0)),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            telemetry_age_s=float(data.get("telemetry_age_s", 0.0)),
            telemetry_status=status,
            operator_override=bool(data.get("operator_override", False)),
            estop_active=bool(data.get("estop_active", False)),
            units=units,
        )


@dataclass(frozen=True)
class ControlAction:
    """Explicit, auditable control action produced by the kernel."""

    action: ActionType
    priority: int = 50
    mw: float | None = None
    mvar: float | None = None
    step: int | None = None
    target_unit: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action": self.action.value,
            "priority": self.priority,
        }
        if self.mw is not None:
            out["mw"] = round(self.mw, 3)
        if self.mvar is not None:
            out["mvar"] = round(self.mvar, 3)
        if self.step is not None:
            out["step"] = self.step
        if self.target_unit is not None:
            out["target_unit"] = self.target_unit
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass(frozen=True)
class ControlDecision:
    """Complete decision record returned per control cycle."""

    decision_id: str
    timestamp_utc: str
    config_name: str
    severity: Severity
    state: GridState
    actions: tuple[ControlAction, ...]
    warnings: tuple[str, ...] = ()
    alerts: tuple[str, ...] = ()
    interlocks_triggered: tuple[str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0

    @classmethod
    def create(
        cls,
        *,
        config_name: str,
        severity: Severity,
        state: GridState,
        actions: list[ControlAction],
        warnings: list[str] | None = None,
        alerts: list[str] | None = None,
        interlocks_triggered: list[str] | None = None,
        metrics: dict[str, float] | None = None,
        latency_ms: float = 0.0,
    ) -> ControlDecision:
        ordered = tuple(sorted(actions, key=lambda a: a.priority))
        return cls(
            decision_id=uuid.uuid4().hex[:12],
            timestamp_utc=utc_now_iso(),
            config_name=config_name,
            severity=severity,
            state=state,
            actions=ordered,
            warnings=tuple(warnings or ()),
            alerts=tuple(alerts or ()),
            interlocks_triggered=tuple(interlocks_triggered or ()),
            metrics={k: round(float(v), 4) for k, v in (metrics or {}).items()},
            latency_ms=round(float(latency_ms), 4),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "timestamp_utc": self.timestamp_utc,
            "config_name": self.config_name,
            "severity": self.severity.value,
            "state": self.state.to_dict(),
            "actions": [a.to_dict() for a in self.actions],
            "warnings": list(self.warnings),
            "alerts": list(self.alerts),
            "interlocks_triggered": list(self.interlocks_triggered),
            "metrics": self.metrics,
            "latency_ms": self.latency_ms,
        }
