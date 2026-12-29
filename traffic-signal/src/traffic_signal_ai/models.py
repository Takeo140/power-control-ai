"""Typed domain models for urban intersections, telemetry, phases, and decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any
import uuid


class Approach(str, Enum):
    NORTH = "N"
    SOUTH = "S"
    EAST = "E"
    WEST = "W"


class Phase(str, Enum):
    NS_THROUGH = "ns_through"
    NS_LEFT = "ns_left"
    EW_THROUGH = "ew_through"
    EW_LEFT = "ew_left"
    PED_SCRAMBLE = "ped_scramble"
    ALL_RED = "all_red"


class SignalStage(str, Enum):
    GREEN = "green"
    YELLOW = "yellow"
    ALL_RED = "all_red"
    FLASH_FAILSAFE = "flash_failsafe"


class ControlMode(str, Enum):
    ADAPTIVE = "adaptive"
    FIXED_TIME = "fixed_time"
    EMERGENCY_PREEMPTION = "emergency_preemption"
    MANUAL_OVERRIDE = "manual_override"
    FLASH_FAILSAFE = "flash_failsafe"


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


# Mapping of which approaches are served during each active green phase
PHASE_APPROACHES: dict[Phase, tuple[Approach, ...]] = {
    Phase.NS_THROUGH: (Approach.NORTH, Approach.SOUTH),
    Phase.NS_LEFT: (Approach.NORTH, Approach.SOUTH),
    Phase.EW_THROUGH: (Approach.EAST, Approach.WEST),
    Phase.EW_LEFT: (Approach.EAST, Approach.WEST),
    Phase.PED_SCRAMBLE: (),
    Phase.ALL_RED: (),
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ApproachTelemetry:
    """Real-time sensor telemetry for one incoming approach."""

    queue_veh: float = 0.0
    arrival_rate_vps: float = 0.0
    occupancy: float = 0.0  # 0.0 .. 1.0
    avg_speed_kmh: float = 35.0
    ped_waiting: int = 0
    ped_max_wait_s: float = 0.0
    downstream_occupancy: float = 0.0  # 0.0 .. 1.0 for spillback prevention
    emergency_vehicle: bool = False
    emergency_eta_s: float | None = None
    transit_bus_waiting: bool = False
    transit_delay_s: float = 0.0
    lane_blocked: bool = False

    def has_non_finite(self) -> list[str]:
        bad: list[str] = []
        for name, val in (
            ("queue_veh", self.queue_veh),
            ("arrival_rate_vps", self.arrival_rate_vps),
            ("occupancy", self.occupancy),
            ("avg_speed_kmh", self.avg_speed_kmh),
            ("ped_max_wait_s", self.ped_max_wait_s),
            ("downstream_occupancy", self.downstream_occupancy),
            ("transit_delay_s", self.transit_delay_s),
        ):
            if not math.isfinite(val):
                bad.append(name)
        if self.emergency_eta_s is not None and not math.isfinite(self.emergency_eta_s):
            bad.append("emergency_eta_s")
        return bad

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ApproachTelemetry:
        return cls(
            queue_veh=float(data.get("queue_veh", 0.0)),
            arrival_rate_vps=float(data.get("arrival_rate_vps", 0.0)),
            occupancy=float(data.get("occupancy", 0.0)),
            avg_speed_kmh=float(data.get("avg_speed_kmh", 35.0)),
            ped_waiting=int(data.get("ped_waiting", 0)),
            ped_max_wait_s=float(data.get("ped_max_wait_s", 0.0)),
            downstream_occupancy=float(data.get("downstream_occupancy", 0.0)),
            emergency_vehicle=bool(data.get("emergency_vehicle", False)),
            emergency_eta_s=(
                None if data.get("emergency_eta_s") is None else float(data["emergency_eta_s"])
            ),
            transit_bus_waiting=bool(data.get("transit_bus_waiting", False)),
            transit_delay_s=float(data.get("transit_delay_s", 0.0)),
            lane_blocked=bool(data.get("lane_blocked", False)),
        )


@dataclass(frozen=True)
class IntersectionState:
    """Complete snapshot of an intersection at timestamp_s."""

    intersection_id: str = "INT-001"
    timestamp_s: float = 0.0
    current_phase: Phase = Phase.NS_THROUGH
    stage: SignalStage = SignalStage.GREEN
    stage_elapsed_s: float = 0.0
    pending_phase: Phase | None = None
    approaches: dict[Approach, ApproachTelemetry] = field(default_factory=dict)
    telemetry_age_s: float = 0.0
    telemetry_status: TelemetryStatus = TelemetryStatus.OK
    manual_override: bool = False
    manual_phase: Phase | None = None
    estop_flash: bool = False

    def total_queue(self) -> float:
        return sum(a.queue_veh for a in self.approaches.values())

    def total_peds(self) -> int:
        return sum(a.ped_waiting for a in self.approaches.values())

    def has_non_finite(self) -> list[str]:
        bad: list[str] = []
        for name, val in (
            ("timestamp_s", self.timestamp_s),
            ("stage_elapsed_s", self.stage_elapsed_s),
            ("telemetry_age_s", self.telemetry_age_s),
        ):
            if not math.isfinite(val):
                bad.append(name)
        for app, tel in self.approaches.items():
            for field_name in tel.has_non_finite():
                bad.append(f"{app.value}.{field_name}")
        return bad

    def to_dict(self) -> dict[str, Any]:
        return {
            "intersection_id": self.intersection_id,
            "timestamp_s": self.timestamp_s,
            "current_phase": self.current_phase.value,
            "stage": self.stage.value,
            "stage_elapsed_s": self.stage_elapsed_s,
            "pending_phase": self.pending_phase.value if self.pending_phase else None,
            "approaches": {k.value: v.to_dict() for k, v in self.approaches.items()},
            "telemetry_age_s": self.telemetry_age_s,
            "telemetry_status": self.telemetry_status.value,
            "manual_override": self.manual_override,
            "manual_phase": self.manual_phase.value if self.manual_phase else None,
            "estop_flash": self.estop_flash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IntersectionState:
        raw_apps = data.get("approaches", {}) or {}
        apps: dict[Approach, ApproachTelemetry] = {}
        for k, v in raw_apps.items():
            app_key = k if isinstance(k, Approach) else Approach(k)
            tel = v if isinstance(v, ApproachTelemetry) else ApproachTelemetry.from_dict(v)
            apps[app_key] = tel
        return cls(
            intersection_id=str(data.get("intersection_id", "INT-001")),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            current_phase=Phase(data.get("current_phase", Phase.NS_THROUGH.value)),
            stage=SignalStage(data.get("stage", SignalStage.GREEN.value)),
            stage_elapsed_s=float(data.get("stage_elapsed_s", 0.0)),
            pending_phase=(
                None if data.get("pending_phase") is None else Phase(data["pending_phase"])
            ),
            approaches=apps,
            telemetry_age_s=float(data.get("telemetry_age_s", 0.0)),
            telemetry_status=TelemetryStatus(
                data.get("telemetry_status", TelemetryStatus.OK.value)
            ),
            manual_override=bool(data.get("manual_override", False)),
            manual_phase=(
                None if data.get("manual_phase") is None else Phase(data["manual_phase"])
            ),
            estop_flash=bool(data.get("estop_flash", False)),
        )


@dataclass(frozen=True)
class ControlDecision:
    """Explicit, auditable signal decision emitted on every control tick."""

    decision_id: str
    timestamp_utc: str
    intersection_id: str
    config_name: str
    mode: ControlMode
    severity: Severity
    next_phase: Phase
    next_stage: SignalStage
    pending_phase: Phase | None
    hold_duration_s: float
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    alerts: tuple[str, ...] = ()
    interlocks_triggered: tuple[str, ...] = ()
    phase_scores: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0

    @classmethod
    def create(
        cls,
        *,
        intersection_id: str,
        config_name: str,
        mode: ControlMode,
        severity: Severity,
        next_phase: Phase,
        next_stage: SignalStage,
        pending_phase: Phase | None = None,
        hold_duration_s: float = 1.0,
        reasons: list[str] | None = None,
        warnings: list[str] | None = None,
        alerts: list[str] | None = None,
        interlocks_triggered: list[str] | None = None,
        phase_scores: dict[str, float] | None = None,
        metrics: dict[str, float] | None = None,
        latency_ms: float = 0.0,
    ) -> ControlDecision:
        return cls(
            decision_id=uuid.uuid4().hex[:12],
            timestamp_utc=utc_now_iso(),
            intersection_id=intersection_id,
            config_name=config_name,
            mode=mode,
            severity=severity,
            next_phase=next_phase,
            next_stage=next_stage,
            pending_phase=pending_phase,
            hold_duration_s=round(float(hold_duration_s), 2),
            reasons=tuple(reasons or ()),
            warnings=tuple(warnings or ()),
            alerts=tuple(alerts or ()),
            interlocks_triggered=tuple(interlocks_triggered or ()),
            phase_scores={k: round(float(v), 3) for k, v in (phase_scores or {}).items()},
            metrics={k: round(float(v), 4) for k, v in (metrics or {}).items()},
            latency_ms=round(float(latency_ms), 4),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "timestamp_utc": self.timestamp_utc,
            "intersection_id": self.intersection_id,
            "config_name": self.config_name,
            "mode": self.mode.value,
            "severity": self.severity.value,
            "next_phase": self.next_phase.value,
            "next_stage": self.next_stage.value,
            "pending_phase": self.pending_phase.value if self.pending_phase else None,
            "hold_duration_s": self.hold_duration_s,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "alerts": list(self.alerts),
            "interlocks_triggered": list(self.interlocks_triggered),
            "phase_scores": self.phase_scores,
            "metrics": self.metrics,
            "latency_ms": self.latency_ms,
        }
