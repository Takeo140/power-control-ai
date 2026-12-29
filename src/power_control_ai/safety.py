"""Safety interlock layer: telemetry validation, plausibility checks, E-stop, UFLS."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import GridConfig
from .models import ActionType, ControlAction, GridState, Severity, TelemetryStatus


@dataclass
class SafetyResult:
    """Outcome of running safety interlocks before normal control logic."""

    bypass_controller: bool = False
    severity: Severity = Severity.NORMAL
    actions: list[ControlAction] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    interlocks_triggered: list[str] = field(default_factory=list)


class SafetyInterlock:
    """Deterministic guardrails executed on every cycle before/around control."""

    def __init__(self, config: GridConfig) -> None:
        self.config = config
        self._last_state: GridState | None = None

    def reset(self) -> None:
        self._last_state = None

    def check(self, state: GridState) -> SafetyResult:
        res = SafetyResult()
        cfg = self.config

        # 1. Operator emergency stop / manual override lock
        if state.estop_active:
            res.bypass_controller = True
            res.severity = Severity.FAULT
            res.interlocks_triggered.append("estop_active")
            res.alerts.append("Emergency stop active: automated control inhibited.")
            res.actions.append(
                ControlAction(
                    action=ActionType.SAFE_HOLD,
                    priority=1,
                    reason="estop_active",
                )
            )
            res.actions.append(
                ControlAction(
                    action=ActionType.OPERATOR_ALERT,
                    priority=2,
                    reason="E-stop engaged; manual clearance required.",
                )
            )
            return res

        if state.operator_override:
            res.bypass_controller = True
            res.severity = Severity.WARNING
            res.interlocks_triggered.append("operator_override")
            res.warnings.append("Operator manual override active: holding advisory output.")
            res.actions.append(
                ControlAction(
                    action=ActionType.SAFE_HOLD,
                    priority=5,
                    reason="operator_override",
                )
            )
            return res

        # 2. Finite numeric check
        non_finite = state.has_non_finite()
        if non_finite:
            res.bypass_controller = True
            res.severity = Severity.FAULT
            res.interlocks_triggered.append("non_finite_telemetry")
            res.alerts.append(f"Non-finite telemetry values detected: {non_finite}")
            res.actions.append(
                ControlAction(
                    action=ActionType.SAFE_HOLD,
                    priority=1,
                    reason=f"sensor_fault: non-finite {non_finite}",
                )
            )
            res.actions.append(
                ControlAction(
                    action=ActionType.OPERATOR_ALERT,
                    priority=2,
                    reason="Inspect RTU/SCADA telemetry pipeline.",
                )
            )
            return res

        # 3. Telemetry quality & staleness watchdog
        if state.telemetry_status == TelemetryStatus.BAD_QUALITY:
            res.bypass_controller = True
            res.severity = Severity.FAULT
            res.interlocks_triggered.append("bad_telemetry_quality")
            res.alerts.append("Telemetry flagged BAD_QUALITY.")
            res.actions.append(
                ControlAction(
                    action=ActionType.SAFE_HOLD,
                    priority=1,
                    reason="telemetry_bad_quality",
                )
            )
            return res

        if (
            state.telemetry_status == TelemetryStatus.STALE
            or state.telemetry_age_s > cfg.max_telemetry_age_s
        ):
            res.bypass_controller = True
            res.severity = Severity.FAULT
            res.interlocks_triggered.append("stale_telemetry")
            res.alerts.append(
                f"Telemetry stale (age={state.telemetry_age_s:.2f}s > {cfg.max_telemetry_age_s:.2f}s)."
            )
            res.actions.append(
                ControlAction(
                    action=ActionType.SAFE_HOLD,
                    priority=1,
                    reason="stale_telemetry_watchdog",
                )
            )
            return res

        # 4. Physical plausibility checks
        fault_reasons: list[str] = []
        if not (cfg.freq_plausible_min_hz <= state.freq_hz <= cfg.freq_plausible_max_hz):
            fault_reasons.append(f"freq_hz={state.freq_hz:.3f} out of plausible range")
        if not (cfg.voltage_plausible_min_pu <= state.voltage_pu <= cfg.voltage_plausible_max_pu):
            fault_reasons.append(f"voltage_pu={state.voltage_pu:.3f} out of plausible range")
        if state.load_mw < 0:
            fault_reasons.append(f"negative load_mw={state.load_mw:.2f}")
        if state.gen_mw < 0:
            fault_reasons.append(f"negative gen_mw={state.gen_mw:.2f}")
        if state.noncritical_shed_mw < 0 or state.critical_shed_mw < 0:
            fault_reasons.append("negative shed load value")
        if state.bess_soc_pct is not None and not (0.0 <= state.bess_soc_pct <= 100.0):
            fault_reasons.append(f"bess_soc_pct={state.bess_soc_pct:.1f} out of [0, 100]")

        if fault_reasons:
            res.bypass_controller = True
            res.severity = Severity.FAULT
            res.interlocks_triggered.append("sensor_plausibility_fault")
            msg = "; ".join(fault_reasons)
            res.alerts.append(f"Sensor plausibility fault: {msg}")
            res.actions.append(
                ControlAction(
                    action=ActionType.SAFE_HOLD,
                    priority=1,
                    reason=f"sensor_plausibility_fault: {msg}",
                )
            )
            res.actions.append(
                ControlAction(
                    action=ActionType.OPERATOR_ALERT,
                    priority=2,
                    reason="Verify instrument transformer / sensor health.",
                )
            )
            return res

        # 5. Rate-of-change spike check (glitch protection)
        if self._last_state is not None:
            dt = state.timestamp_s - self._last_state.timestamp_s
            if dt > 0:
                df_dt = abs(state.freq_hz - self._last_state.freq_hz) / dt
                dv_dt = abs(state.voltage_pu - self._last_state.voltage_pu) / dt
                if df_dt > cfg.max_freq_jump_per_s:
                    res.warnings.append(
                        f"High RoCoF observed: {df_dt:.2f} Hz/s (limit {cfg.max_freq_jump_per_s:.2f} Hz/s)."
                    )
                    res.interlocks_triggered.append("rocof_warning")
                    if res.severity == Severity.NORMAL:
                        res.severity = Severity.WARNING
                if dv_dt > cfg.max_voltage_jump_per_s:
                    res.warnings.append(
                        f"Rapid voltage jump observed: {dv_dt:.3f} pu/s."
                    )
                    res.interlocks_triggered.append("voltage_jump_warning")
                    if res.severity == Severity.NORMAL:
                        res.severity = Severity.WARNING

        # 6. Emergency critical band flags (controller still acts, plus high-priority alerts)
        freq_err = state.freq_hz - cfg.nominal_freq_hz
        if abs(freq_err) >= cfg.freq_critical_band_hz:
            res.severity = Severity.CRITICAL
            res.interlocks_triggered.append("emergency_frequency_band")
            res.alerts.append(
                f"Critical frequency deviation: {state.freq_hz:.3f} Hz (err={freq_err:+.3f} Hz)."
            )
            res.actions.append(
                ControlAction(
                    action=ActionType.EMERGENCY_TRIP_ALERT,
                    priority=3,
                    reason="frequency_critical_band",
                )
            )
        elif abs(freq_err) >= cfg.freq_warning_band_hz:
            if res.severity == Severity.NORMAL:
                res.severity = Severity.WARNING
            res.warnings.append(
                f"Frequency warning band: {state.freq_hz:.3f} Hz (err={freq_err:+.3f} Hz)."
            )

        if state.voltage_pu <= cfg.voltage_critical_low_pu or state.voltage_pu >= cfg.voltage_critical_high_pu:
            res.severity = Severity.CRITICAL
            res.interlocks_triggered.append("emergency_voltage_band")
            res.alerts.append(
                f"Critical voltage excursion: {state.voltage_pu:.3f} pu."
            )
            res.actions.append(
                ControlAction(
                    action=ActionType.OPERATOR_ALERT,
                    priority=4,
                    reason="voltage_critical_band",
                )
            )

        self._last_state = state
        return res
