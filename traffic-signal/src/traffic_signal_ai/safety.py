"""Safety interlock layer: conflict-free transitions, min-green, watchdog, failsafe."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import IntersectionConfig
from .models import (
    ControlMode,
    IntersectionState,
    Phase,
    Severity,
    SignalStage,
    TelemetryStatus,
)


@dataclass
class SafetyResult:
    bypass_adaptive: bool = False
    mode: ControlMode = ControlMode.ADAPTIVE
    severity: Severity = Severity.NORMAL
    forced_phase: Phase | None = None
    forced_stage: SignalStage | None = None
    forced_pending: Phase | None = None
    hold_duration_s: float = 1.0
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    interlocks_triggered: list[str] = field(default_factory=list)


class SafetyInterlock:
    """Enforces immutable traffic engineering safety invariants on every tick."""

    def __init__(self, config: IntersectionConfig) -> None:
        self.config = config

    def check_pre_decision(self, state: IntersectionState) -> SafetyResult:
        res = SafetyResult()
        cfg = self.config

        # 1. Hardware / operator emergency flash
        if state.estop_flash:
            res.bypass_adaptive = True
            res.mode = ControlMode.FLASH_FAILSAFE
            res.severity = Severity.FAULT
            res.forced_phase = Phase.ALL_RED
            res.forced_stage = SignalStage.FLASH_FAILSAFE
            res.interlocks_triggered.append("estop_flash")
            res.alerts.append("Emergency flash lock active; automated control halted.")
            res.reasons.append("estop_flash_active")
            return res

        # 2. If currently inside mandatory clearance interval (YELLOW or ALL_RED), finish it!
        if state.stage == SignalStage.YELLOW:
            if state.stage_elapsed_s < cfg.yellow_s:
                res.bypass_adaptive = True
                res.severity = Severity.NORMAL
                res.forced_phase = state.current_phase
                res.forced_stage = SignalStage.YELLOW
                res.forced_pending = state.pending_phase
                res.hold_duration_s = max(0.1, cfg.yellow_s - state.stage_elapsed_s)
                res.interlocks_triggered.append("clearance_yellow_lock")
                res.reasons.append("completing_mandatory_yellow_clearance")
                return res
            # Transition YELLOW -> ALL_RED
            res.bypass_adaptive = True
            res.forced_phase = Phase.ALL_RED
            res.forced_stage = SignalStage.ALL_RED
            res.forced_pending = state.pending_phase or Phase.NS_THROUGH
            res.hold_duration_s = cfg.all_red_s
            res.interlocks_triggered.append("yellow_to_all_red")
            res.reasons.append("entering_mandatory_all_red_clearance")
            return res

        if state.stage == SignalStage.ALL_RED:
            if state.stage_elapsed_s < cfg.all_red_s:
                res.bypass_adaptive = True
                res.forced_phase = Phase.ALL_RED
                res.forced_stage = SignalStage.ALL_RED
                res.forced_pending = state.pending_phase
                res.hold_duration_s = max(0.1, cfg.all_red_s - state.stage_elapsed_s)
                res.interlocks_triggered.append("clearance_all_red_lock")
                res.reasons.append("completing_mandatory_all_red_clearance")
                return res
            # Clearance complete -> release green to pending_phase
            target = state.pending_phase or Phase.NS_THROUGH
            res.bypass_adaptive = True
            res.forced_phase = target
            res.forced_stage = SignalStage.GREEN
            res.forced_pending = None
            res.hold_duration_s = cfg.scramble_green_s if target == Phase.PED_SCRAMBLE else cfg.min_green_s
            res.interlocks_triggered.append("clearance_complete_release_green")
            res.reasons.append(f"releasing_green_to_{target.value}")
            return res

        # 3. Telemetry health & plausibility checks
        non_finite = state.has_non_finite()
        fault_msg: str | None = None
        if non_finite:
            fault_msg = f"non_finite_telemetry: {non_finite}"
        elif state.telemetry_status == TelemetryStatus.BAD_QUALITY:
            fault_msg = "telemetry_bad_quality"
        elif (
            state.telemetry_status == TelemetryStatus.STALE
            or state.telemetry_age_s > cfg.max_telemetry_age_s
        ):
            fault_msg = f"stale_telemetry (age={state.telemetry_age_s:.1f}s)"
        else:
            for app, tel in state.approaches.items():
                if tel.queue_veh < 0 or tel.queue_veh > cfg.max_plausible_queue_veh:
                    fault_msg = f"implausible_queue ({app.value}={tel.queue_veh})"
                    break
                if not (0.0 <= tel.occupancy <= 1.0) or not (0.0 <= tel.downstream_occupancy <= 1.0):
                    fault_msg = f"implausible_occupancy ({app.value})"
                    break
                if tel.ped_waiting < 0 or tel.arrival_rate_vps < 0:
                    fault_msg = f"negative_count_or_rate ({app.value})"
                    break

        if fault_msg is not None:
            res.bypass_adaptive = True
            res.severity = Severity.FAULT
            res.interlocks_triggered.append("sensor_fault_fallback")
            res.alerts.append(f"Sensor fault detected ({fault_msg}); engaging {cfg.fallback_on_sensor_fault}.")
            if cfg.fallback_on_sensor_fault == "flash_failsafe":
                res.mode = ControlMode.FLASH_FAILSAFE
                res.forced_phase = Phase.ALL_RED
                res.forced_stage = SignalStage.FLASH_FAILSAFE
                res.reasons.append(f"fallback_flash: {fault_msg}")
            else:
                res.mode = ControlMode.FIXED_TIME
                target_dur = (
                    cfg.fixed_ns_green_s
                    if state.current_phase in (Phase.NS_THROUGH, Phase.NS_LEFT)
                    else cfg.fixed_ew_green_s
                )
                if state.stage_elapsed_s >= target_dur:
                    nxt = (
                        Phase.EW_THROUGH
                        if state.current_phase in (Phase.NS_THROUGH, Phase.NS_LEFT, Phase.PED_SCRAMBLE)
                        else Phase.NS_THROUGH
                    )
                    res.forced_phase = state.current_phase
                    res.forced_stage = SignalStage.YELLOW
                    res.forced_pending = nxt
                    res.hold_duration_s = cfg.yellow_s
                    res.reasons.append(f"fallback_fixed_time_switch: {fault_msg}")
                else:
                    res.forced_phase = state.current_phase
                    res.forced_stage = SignalStage.GREEN
                    res.hold_duration_s = max(0.5, target_dur - state.stage_elapsed_s)
                    res.reasons.append(f"fallback_fixed_time_hold: {fault_msg}")
            return res

        # 4. Operator manual override (still respects yellow/all-red clearance!)
        if state.manual_override and state.manual_phase is not None:
            res.bypass_adaptive = True
            res.mode = ControlMode.MANUAL_OVERRIDE
            res.severity = Severity.WARNING
            res.interlocks_triggered.append("manual_override")
            if state.manual_phase == state.current_phase:
                res.forced_phase = state.current_phase
                res.forced_stage = SignalStage.GREEN
                res.reasons.append("manual_override_hold")
            elif state.stage_elapsed_s >= cfg.min_green_s:
                res.forced_phase = state.current_phase
                res.forced_stage = SignalStage.YELLOW
                res.forced_pending = state.manual_phase
                res.hold_duration_s = cfg.yellow_s
                res.reasons.append(f"manual_override_transition_to_{state.manual_phase.value}")
            else:
                res.forced_phase = state.current_phase
                res.forced_stage = SignalStage.GREEN
                res.warnings.append("Manual override queued until min_green_s completes.")
                res.reasons.append("manual_override_wait_min_green")
            return res

        return res

    def safe_transition(
        self,
        state: IntersectionState,
        desired_phase: Phase,
        *,
        emergency: bool = False,
    ) -> tuple[Phase, SignalStage, Phase | None, list[str]]:
        """Enforce min_green and yellow→all-red clearance when switching phases."""
        cfg = self.config
        interlocks: list[str] = []

        if desired_phase == state.current_phase:
            return state.current_phase, SignalStage.GREEN, None, interlocks

        min_req = (
            cfg.scramble_green_s
            if state.current_phase == Phase.PED_SCRAMBLE
            else cfg.min_green_s
        )
        # Even emergency preemption respects a shortened floor (min_green_s or 6s for EVP)
        if emergency:
            min_req = min(min_req, 6.0)

        if state.stage_elapsed_s < min_req:
            interlocks.append("min_green_lock")
            return state.current_phase, SignalStage.GREEN, None, interlocks

        # Always initiate YELLOW clearance instead of direct green-to-green jump
        interlocks.append("conflict_free_yellow_transition")
        return state.current_phase, SignalStage.YELLOW, desired_phase, interlocks
