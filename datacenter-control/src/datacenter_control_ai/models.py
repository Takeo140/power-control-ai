"""Typed domain models for data center racks, cooling, UPS/PDU, and control actions."""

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
    SCALE_UP_NODES = "scale_up_nodes"
    SCALE_DOWN_NODES = "scale_down_nodes"
    SET_POWER_CAP = "set_power_cap_kw"
    THROTTLE_BATCH_JOBS = "throttle_batch_jobs"
    SHED_NONCRITICAL_WORKLOAD = "shed_noncritical_workload"
    RESTORE_BATCH_JOBS = "restore_batch_jobs"
    SET_CRAC_SETPOINT = "set_crac_setpoint_c"
    SET_FAN_SPEED = "set_fan_speed_pct"
    ENABLE_FREE_COOLING = "enable_free_cooling"
    DISABLE_FREE_COOLING = "disable_free_cooling"
    ACTIVATE_EMERGENCY_COOLING = "activate_emergency_cooling"
    DISCHARGE_BESS_PEAK_SHAVE = "discharge_bess_peak_shave_kw"
    GRACEFUL_DRAIN_UPS = "graceful_drain_ups"
    OPERATOR_ALERT = "operator_alert"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ServerRackState:
    """Optional per-rack telemetry for thermal-aware workload balancing."""

    rack_id: str
    active_nodes: int
    total_nodes: int
    cpu_util_pct: float
    power_kw: float
    inlet_temp_c: float
    exhaust_temp_c: float


@dataclass(frozen=True)
class DataCenterState:
    """Snapshot of data center compute, thermal, and power telemetry."""

    dc_id: str = "DC-01"
    timestamp_s: float = 0.0

    # Compute / workload
    active_nodes: int = 80
    total_nodes: int = 120
    cpu_util_pct: float = 55.0
    p99_latency_ms: float = 45.0
    batch_queue_pct: float = 20.0
    batch_throttled: bool = False

    # Power & UPS / BESS
    it_power_kw: float = 400.0
    cooling_power_kw: float = 120.0
    pdu_capacity_kw: float = 650.0
    grid_available: bool = True
    ups_soc_pct: float = 98.0
    bess_soc_pct: float | None = 70.0

    # Thermal & HVAC / CRAC
    inlet_temp_c: float = 22.0
    max_rack_temp_c: float = 26.0
    ambient_temp_c: float = 14.0
    crac_setpoint_c: float = 21.0
    fan_speed_pct: float = 55.0
    free_cooling_active: bool = False

    # Telemetry & operator state
    telemetry_age_s: float = 0.0
    telemetry_status: TelemetryStatus = TelemetryStatus.OK
    manual_override: bool = False
    estop_active: bool = False
    racks: tuple[ServerRackState, ...] = ()

    @property
    def total_power_kw(self) -> float:
        return self.it_power_kw + self.cooling_power_kw

    @property
    def pue(self) -> float:
        if self.it_power_kw <= 0:
            return 0.0
        return self.total_power_kw / self.it_power_kw

    def has_non_finite(self) -> list[str]:
        bad: list[str] = []
        checks = {
            "timestamp_s": self.timestamp_s,
            "cpu_util_pct": self.cpu_util_pct,
            "p99_latency_ms": self.p99_latency_ms,
            "batch_queue_pct": self.batch_queue_pct,
            "it_power_kw": self.it_power_kw,
            "cooling_power_kw": self.cooling_power_kw,
            "pdu_capacity_kw": self.pdu_capacity_kw,
            "ups_soc_pct": self.ups_soc_pct,
            "inlet_temp_c": self.inlet_temp_c,
            "max_rack_temp_c": self.max_rack_temp_c,
            "ambient_temp_c": self.ambient_temp_c,
            "crac_setpoint_c": self.crac_setpoint_c,
            "fan_speed_pct": self.fan_speed_pct,
            "telemetry_age_s": self.telemetry_age_s,
        }
        if self.bess_soc_pct is not None:
            checks["bess_soc_pct"] = self.bess_soc_pct
        for name, val in checks.items():
            if not math.isfinite(val):
                bad.append(name)
        return bad

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["telemetry_status"] = self.telemetry_status.value
        data["total_power_kw"] = round(self.total_power_kw, 3)
        data["pue"] = round(self.pue, 4)
        data["racks"] = [asdict(r) for r in self.racks]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataCenterState:
        raw_racks = data.get("racks", ()) or ()
        racks = tuple(ServerRackState(**r) if isinstance(r, dict) else r for r in raw_racks)
        return cls(
            dc_id=str(data.get("dc_id", "DC-01")),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            active_nodes=int(data.get("active_nodes", 80)),
            total_nodes=int(data.get("total_nodes", 120)),
            cpu_util_pct=float(data.get("cpu_util_pct", 55.0)),
            p99_latency_ms=float(data.get("p99_latency_ms", 45.0)),
            batch_queue_pct=float(data.get("batch_queue_pct", 20.0)),
            batch_throttled=bool(data.get("batch_throttled", False)),
            it_power_kw=float(data.get("it_power_kw", 400.0)),
            cooling_power_kw=float(data.get("cooling_power_kw", 120.0)),
            pdu_capacity_kw=float(data.get("pdu_capacity_kw", 650.0)),
            grid_available=bool(data.get("grid_available", True)),
            ups_soc_pct=float(data.get("ups_soc_pct", 98.0)),
            bess_soc_pct=None if data.get("bess_soc_pct") is None else float(data["bess_soc_pct"]),
            inlet_temp_c=float(data.get("inlet_temp_c", 22.0)),
            max_rack_temp_c=float(data.get("max_rack_temp_c", 26.0)),
            ambient_temp_c=float(data.get("ambient_temp_c", 14.0)),
            crac_setpoint_c=float(data.get("crac_setpoint_c", 21.0)),
            fan_speed_pct=float(data.get("fan_speed_pct", 55.0)),
            free_cooling_active=bool(data.get("free_cooling_active", False)),
            telemetry_age_s=float(data.get("telemetry_age_s", 0.0)),
            telemetry_status=TelemetryStatus(data.get("telemetry_status", TelemetryStatus.OK.value)),
            manual_override=bool(data.get("manual_override", False)),
            estop_active=bool(data.get("estop_active", False)),
            racks=racks,
        )


@dataclass(frozen=True)
class ControlAction:
    action: ActionType
    priority: int = 50
    value: float | int | None = None
    unit: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action": self.action.value,
            "priority": self.priority,
        }
        if self.value is not None:
            out["value"] = round(self.value, 3) if isinstance(self.value, float) else self.value
        if self.unit:
            out["unit"] = self.unit
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass(frozen=True)
class ControlDecision:
    decision_id: str
    timestamp_utc: str
    dc_id: str
    config_name: str
    severity: Severity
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
        dc_id: str,
        config_name: str,
        severity: Severity,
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
            dc_id=dc_id,
            config_name=config_name,
            severity=severity,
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
            "dc_id": self.dc_id,
            "config_name": self.config_name,
            "severity": self.severity.value,
            "actions": [a.to_dict() for a in self.actions],
            "warnings": list(self.warnings),
            "alerts": list(self.alerts),
            "interlocks_triggered": list(self.interlocks_triggered),
            "metrics": self.metrics,
            "latency_ms": self.latency_ms,
        }
