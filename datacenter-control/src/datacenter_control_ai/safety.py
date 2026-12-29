"""Safety interlock layer: thermal runaway, UPS critical drain, sensor fault failsafe."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import DataCenterConfig
from .models import (
    ActionType,
    ControlAction,
    DataCenterState,
    Severity,
    TelemetryStatus,
)


@dataclass
class SafetyResult:
    bypass_optimizer: bool = False
    severity: Severity = Severity.NORMAL
    actions: list[ControlAction] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    interlocks_triggered: list[str] = field(default_factory=list)


class SafetyInterlock:
    """Deterministic guardrails protecting hardware, power breakers, and uptime."""

    def __init__(self, config: DataCenterConfig) -> None:
        self.config = config

    def check(self, state: DataCenterState) -> SafetyResult:
        res = SafetyResult()
        cfg = self.config

        # 1. E-stop & manual override
        if state.estop_active:
            res.bypass_optimizer = True
            res.severity = Severity.FAULT
            res.interlocks_triggered.append("estop_active")
            res.alerts.append("Emergency stop active: automated optimization halted.")
            res.actions.append(ControlAction(ActionType.SAFE_HOLD, priority=1, reason="estop_active"))
            res.actions.append(ControlAction(ActionType.ACTIVATE_EMERGENCY_COOLING, priority=2, value=100.0, unit="%", reason="fail_safe_max_cooling"))
            res.actions.append(ControlAction(ActionType.OPERATOR_ALERT, priority=3, reason="E-stop requires manual clearance."))
            return res

        if state.manual_override:
            res.bypass_optimizer = True
            res.severity = Severity.WARNING
            res.interlocks_triggered.append("manual_override")
            res.warnings.append("Manual override active: holding advisory state.")
            res.actions.append(ControlAction(ActionType.SAFE_HOLD, priority=5, reason="manual_override"))
            return res

        # 2. Telemetry health & plausibility checks
        fault_reason: str | None = None
        non_finite = state.has_non_finite()
        if non_finite:
            fault_reason = f"non_finite: {non_finite}"
        elif state.telemetry_status == TelemetryStatus.BAD_QUALITY:
            fault_reason = "telemetry_bad_quality"
        elif state.telemetry_status == TelemetryStatus.STALE or state.telemetry_age_s > cfg.max_telemetry_age_s:
            fault_reason = f"stale_telemetry (age={state.telemetry_age_s:.1f}s)"
        elif state.pdu_capacity_kw <= 0 or state.it_power_kw < 0 or state.cooling_power_kw < 0:
            fault_reason = "invalid_power_reading"
        elif not (cfg.temp_plausible_min_c <= state.inlet_temp_c <= cfg.temp_plausible_max_c):
            fault_reason = f"implausible_inlet_temp={state.inlet_temp_c:.1f}C"
        elif not (cfg.temp_plausible_min_c <= state.max_rack_temp_c <= cfg.temp_plausible_max_c + 20.0):
            fault_reason = f"implausible_rack_temp={state.max_rack_temp_c:.1f}C"
        elif not (0.0 <= state.ups_soc_pct <= 100.0):
            fault_reason = f"implausible_ups_soc={state.ups_soc_pct:.1f}%"

        if fault_reason is not None:
            res.bypass_optimizer = True
            res.severity = Severity.FAULT
            res.interlocks_triggered.append("sensor_fault_failsafe")
            res.alerts.append(f"Sensor/telemetry fault ({fault_reason}); enforcing safe cooling.")
            res.actions.append(ControlAction(ActionType.SAFE_HOLD, priority=1, reason=fault_reason))
            res.actions.append(
                ControlAction(
                    ActionType.SET_FAN_SPEED,
                    priority=2,
                    value=max(state.fan_speed_pct, 80.0),
                    unit="%",
                    reason="conservative_cooling_on_sensor_fault",
                )
            )
            res.actions.append(ControlAction(ActionType.OPERATOR_ALERT, priority=3, reason="Inspect DCIM/BMS telemetry."))
            return res

        # 3. Critical UPS battery depletion during grid outage
        if not state.grid_available and state.ups_soc_pct <= cfg.ups_critical_soc_pct:
            res.bypass_optimizer = True
            res.severity = Severity.CRITICAL
            res.interlocks_triggered.append("ups_critical_drain")
            res.alerts.append(
                f"Grid outage & critical UPS SoC ({state.ups_soc_pct:.1f}% <= {cfg.ups_critical_soc_pct:.1f}%): initiating graceful drain."
            )
            res.actions.append(ControlAction(ActionType.GRACEFUL_DRAIN_UPS, priority=1, reason="ups_critical_soc"))
            res.actions.append(ControlAction(ActionType.SHED_NONCRITICAL_WORKLOAD, priority=2, value=100, unit="%", reason="preserve_ups_runtime"))
            res.actions.append(ControlAction(ActionType.OPERATOR_ALERT, priority=3, reason="Prepare generator/failover."))
            return res

        # 4. Critical thermal runaway protection (still allows controller to add load shedding)
        if state.max_rack_temp_c >= cfg.rack_temp_critical_c:
            res.severity = Severity.CRITICAL
            res.interlocks_triggered.append("thermal_critical_cutoff")
            res.alerts.append(
                f"Critical rack temperature: {state.max_rack_temp_c:.1f}C >= {cfg.rack_temp_critical_c:.1f}C."
            )
            res.actions.append(
                ControlAction(
                    ActionType.ACTIVATE_EMERGENCY_COOLING,
                    priority=2,
                    value=100.0,
                    unit="%",
                    reason=f"max_rack_temp={state.max_rack_temp_c:.1f}C",
                )
            )
            res.actions.append(
                ControlAction(
                    ActionType.SHED_NONCRITICAL_WORKLOAD,
                    priority=3,
                    value=100,
                    unit="%",
                    reason="thermal_runaway_prevention",
                )
            )
            res.actions.append(
                ControlAction(
                    ActionType.SET_CRAC_SETPOINT,
                    priority=4,
                    value=cfg.crac_setpoint_min_c,
                    unit="C",
                    reason="emergency_cool_down",
                )
            )
        elif state.max_rack_temp_c >= cfg.rack_temp_warning_c:
            if res.severity == Severity.NORMAL:
                res.severity = Severity.WARNING
            res.warnings.append(
                f"Rack temperature warning: {state.max_rack_temp_c:.1f}C >= {cfg.rack_temp_warning_c:.1f}C."
            )

        return res
