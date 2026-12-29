"""Adaptive Max-Pressure + Queue/Aging traffic signal AI & corridor green-wave coordinator."""

from __future__ import annotations

import time

from .audit import AuditLogger
from .ml import QLearningSignalAgent, TrafficFlowForecaster
from .config import IntersectionConfig
from .models import (
    Approach,
    ControlDecision,
    ControlMode,
    IntersectionState,
    PHASE_APPROACHES,
    Phase,
    Severity,
    SignalStage,
)
from .safety import SafetyInterlock


class TrafficSignalAI:
    """Practical decentralized adaptive traffic signal controller.

    Combines:
      - Immutable safety interlocks (yellow→all-red clearance, min_green, watchdog, failsafe)
      - Max-Pressure scoring with downstream spillback penalty
      - Waiting-time aging & hard anti-starvation guarantee
      - Emergency Vehicle Preemption (EVP)
      - Transit Signal Priority (TSP) for delayed buses
      - Pedestrian scramble phase scheduling
      - Optional arterial green-wave bias from CorridorCoordinator
    """

    def __init__(
        self,
        config: IntersectionConfig | None = None,
        audit_logger: AuditLogger | None = None,
        rl_agent: QLearningSignalAgent | None = None,
        flow_forecaster: TrafficFlowForecaster | None = None,
    ) -> None:
        self.config = config or IntersectionConfig.standard_4way()
        self.config.ensure_valid()
        self.safety = SafetyInterlock(self.config)
        self.audit = audit_logger
        self.rl_agent = rl_agent
        self.flow_forecaster = flow_forecaster
        self.last_rl_action: int = 0
        self._last_served_s: dict[Phase, float] = {
            Phase.NS_THROUGH: 0.0,
            Phase.EW_THROUGH: 0.0,
            Phase.PED_SCRAMBLE: 0.0,
        }

    def reset(self) -> None:
        self._last_served_s = {
            Phase.NS_THROUGH: 0.0,
            Phase.EW_THROUGH: 0.0,
            Phase.PED_SCRAMBLE: 0.0,
        }

    def _candidate_phases(self) -> list[Phase]:
        phases = [Phase.NS_THROUGH, Phase.EW_THROUGH]
        if self.config.enable_ped_scramble:
            phases.append(Phase.PED_SCRAMBLE)
        return phases

    def _phase_wait_time(self, phase: Phase, state: IntersectionState) -> float:
        if state.current_phase == phase and state.stage == SignalStage.GREEN:
            return 0.0
        last = self._last_served_s.get(phase, 0.0)
        return max(0.0, state.timestamp_s - last)

    def _score_phase(
        self,
        phase: Phase,
        state: IntersectionState,
        green_wave_bias: dict[Phase, float] | None = None,
    ) -> float:
        cfg = self.config
        if phase == Phase.PED_SCRAMBLE:
            total_peds = state.total_peds()
            max_ped_wait = max((t.ped_max_wait_s for t in state.approaches.values()), default=0.0)
            if total_peds < cfg.scramble_trigger_peds and max_ped_wait < cfg.scramble_trigger_wait_s:
                return -10.0
            score = total_peds * cfg.weight_pedestrian + max_ped_wait * cfg.weight_wait_age
            if state.current_phase == phase:
                score += cfg.switching_penalty * 0.5
            return score

        approaches = PHASE_APPROACHES.get(phase, ())
        score = 0.0
        for app in approaches:
            tel = state.approaches.get(app)
            if tel is None:
                continue
            # Effective pressure decreases when lane is blocked or downstream is congested (spillback prevention)
            spillback_penalty = 0.0
            if tel.downstream_occupancy >= cfg.spillback_occupancy_threshold:
                spillback_penalty = cfg.weight_downstream_spillback * (
                    tel.downstream_occupancy - cfg.spillback_occupancy_threshold + 0.1
                ) * 4.0
            elif tel.downstream_occupancy > 0.6:
                spillback_penalty = cfg.weight_downstream_spillback * (tel.downstream_occupancy - 0.6)

            q_term = tel.queue_veh * cfg.weight_queue
            arr_term = tel.arrival_rate_vps * cfg.weight_arrival
            ped_term = (0.0 if cfg.enable_ped_scramble else tel.ped_waiting * cfg.weight_pedestrian * 0.5)
            bus_term = (
                cfg.weight_transit_priority + tel.transit_delay_s * 0.15
                if tel.transit_bus_waiting
                else 0.0
            )
            block_factor = 0.35 if tel.lane_blocked else 1.0
            score += (q_term + arr_term + ped_term + bus_term) * block_factor - spillback_penalty

        # Waiting time aging (anti-starvation)
        wait_s = self._phase_wait_time(phase, state)
        score += wait_s * cfg.weight_wait_age

        # Green-wave corridor coordination bias
        if green_wave_bias and phase in green_wave_bias:
            score += green_wave_bias[phase]

        # Switching hysteresis penalty (lost time during yellow + all-red)
        if phase == state.current_phase:
            score += cfg.switching_penalty
        return score

    def _find_emergency_phase(self, state: IntersectionState) -> tuple[Phase, Approach, float] | None:
        if not self.config.evp_enabled:
            return None
        best: tuple[Phase, Approach, float] | None = None
        for app, tel in state.approaches.items():
            if not tel.emergency_vehicle:
                continue
            eta = 0.0 if tel.emergency_eta_s is None else tel.emergency_eta_s
            if eta > self.config.evp_max_eta_s:
                continue
            phase = Phase.NS_THROUGH if app in (Approach.NORTH, Approach.SOUTH) else Phase.EW_THROUGH
            if best is None or eta < best[2]:
                best = (phase, app, eta)
        return best

    def decide(
        self,
        state: IntersectionState,
        *,
        green_wave_bias: dict[Phase, float] | None = None,
        explore: bool = False,
    ) -> ControlDecision:
        t0 = time.perf_counter()
        cfg = self.config

        # Track last served timestamp whenever a phase is green
        if state.stage == SignalStage.GREEN and state.current_phase in self._last_served_s:
            self._last_served_s[state.current_phase] = state.timestamp_s

        # 1. Safety interlock pre-check (clearance lock, watchdog, manual override, E-stop)
        safety_res = self.safety.check_pre_decision(state)
        if safety_res.bypass_adaptive:
            next_phase = safety_res.forced_phase or state.current_phase
            next_stage = safety_res.forced_stage or state.stage
            if next_stage == SignalStage.GREEN and next_phase in self._last_served_s:
                self._last_served_s[next_phase] = state.timestamp_s
            decision = ControlDecision.create(
                intersection_id=state.intersection_id,
                config_name=cfg.name,
                mode=safety_res.mode,
                severity=safety_res.severity,
                next_phase=next_phase,
                next_stage=next_stage,
                pending_phase=safety_res.forced_pending,
                hold_duration_s=safety_res.hold_duration_s,
                reasons=safety_res.reasons,
                warnings=safety_res.warnings,
                alerts=safety_res.alerts,
                interlocks_triggered=safety_res.interlocks_triggered,
                metrics={"total_queue_veh": state.total_queue(), "stage_elapsed_s": state.stage_elapsed_s},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            if self.audit is not None:
                self.audit.record(decision)
            return decision

        reasons: list[str] = []
        warnings: list[str] = []
        alerts: list[str] = []
        interlocks: list[str] = []
        severity = Severity.NORMAL
        mode = ControlMode.ADAPTIVE

        # Spillback warnings
        for app, tel in state.approaches.items():
            if tel.downstream_occupancy >= cfg.spillback_occupancy_threshold:
                warnings.append(f"Downstream spillback risk on {app.value} (occ={tel.downstream_occupancy:.2f}).")
                if severity == Severity.NORMAL:
                    severity = Severity.WARNING
            if tel.lane_blocked:
                warnings.append(f"Incident/blockage reported on approach {app.value}.")
                if severity == Severity.NORMAL:
                    severity = Severity.WARNING

        # 2. Emergency Vehicle Preemption (EVP)
        evp = self._find_emergency_phase(state)
        if evp is not None:
            evp_phase, evp_app, evp_eta = evp
            mode = ControlMode.EMERGENCY_PREEMPTION
            severity = Severity.CRITICAL
            interlocks.append("evp_preemption")
            alerts.append(f"Emergency vehicle detected on {evp_app.value} (ETA={evp_eta:.1f}s).")
            reasons.append(f"evp_priority_for_{evp_app.value}")
            nxt_p, nxt_s, pend, tr_locks = self.safety.safe_transition(state, evp_phase, emergency=True)
            interlocks.extend(tr_locks)
            hold = cfg.yellow_s if nxt_s == SignalStage.YELLOW else 2.0
            decision = ControlDecision.create(
                intersection_id=state.intersection_id,
                config_name=cfg.name,
                mode=mode,
                severity=severity,
                next_phase=nxt_p,
                next_stage=nxt_s,
                pending_phase=pend,
                hold_duration_s=hold,
                reasons=reasons,
                warnings=warnings,
                alerts=alerts,
                interlocks_triggered=interlocks,
                metrics={"total_queue_veh": state.total_queue(), "stage_elapsed_s": state.stage_elapsed_s},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            if self.audit is not None:
                self.audit.record(decision)
            return decision

        # 3. Score all candidate phases (Max-Pressure + aging + TSP + ped + green wave)
        candidates = self._candidate_phases()
        scores = {p: self._score_phase(p, state, green_wave_bias) for p in candidates}
        best_phase = max(scores, key=lambda p: scores[p])
        cur_score = scores.get(state.current_phase, 0.0)
        best_score = scores[best_phase]

        # 4. Anti-starvation & max-green checks
        desired_phase = state.current_phase
        starved = [
            p for p in (Phase.NS_THROUGH, Phase.EW_THROUGH)
            if p != state.current_phase and self._phase_wait_time(p, state) >= cfg.starvation_max_wait_s
        ]

        if starved:
            desired_phase = max(starved, key=lambda p: self._phase_wait_time(p, state))
            interlocks.append("anti_starvation_forced_switch")
            reasons.append(f"anti_starvation_{desired_phase.value}")
            if severity == Severity.NORMAL:
                severity = Severity.WARNING
        elif state.current_phase == Phase.PED_SCRAMBLE:
            if state.stage_elapsed_s >= cfg.scramble_green_s:
                non_scr = {k: v for k, v in scores.items() if k != Phase.PED_SCRAMBLE}
                desired_phase = max(non_scr, key=lambda p: non_scr[p])
                reasons.append("scramble_complete_resume_traffic")
        elif state.stage_elapsed_s >= cfg.max_green_s:
            others = {k: v for k, v in scores.items() if k != state.current_phase}
            if others:
                best_other = max(others, key=lambda p: others[p])
                if others[best_other] > 0.0 or state.total_queue() > 0.0:
                    desired_phase = best_other
                    interlocks.append("max_green_reached")
                    reasons.append(f"max_green_rotate_to_{desired_phase.value}")
        elif self.rl_agent is not None and state.current_phase in (Phase.NS_THROUGH, Phase.EW_THROUGH):
            s_key = self.rl_agent.discretize(state, self.flow_forecaster)
            rl_act = self.rl_agent.select_action(s_key, explore=explore)
            self.last_rl_action = rl_act
            if rl_act == 1:
                desired_phase = Phase.EW_THROUGH if state.current_phase == Phase.NS_THROUGH else Phase.NS_THROUGH
                reasons.append(f"rl_policy_switch_to_{desired_phase.value}")
            else:
                desired_phase = state.current_phase
                reasons.append(f"rl_policy_hold_{state.current_phase.value}")
        elif best_phase != state.current_phase and (best_score - cur_score) >= cfg.min_switch_margin:
            desired_phase = best_phase
            reasons.append(f"max_pressure_switch_to_{best_phase.value} (margin={best_score - cur_score:.2f})")
        else:
            desired_phase = state.current_phase
            reasons.append(f"hold_green_{state.current_phase.value}")

        nxt_p, nxt_s, pend, tr_locks = self.safety.safe_transition(state, desired_phase, emergency=False)
        interlocks.extend(tr_locks)
        hold = cfg.yellow_s if nxt_s == SignalStage.YELLOW else 1.0

        decision = ControlDecision.create(
            intersection_id=state.intersection_id,
            config_name=cfg.name,
            mode=mode,
            severity=severity,
            next_phase=nxt_p,
            next_stage=nxt_s,
            pending_phase=pend,
            hold_duration_s=hold,
            reasons=reasons,
            warnings=warnings,
            alerts=alerts,
            interlocks_triggered=interlocks,
            phase_scores={p.value: s for p, s in scores.items()},
            metrics={
                "total_queue_veh": state.total_queue(),
                "total_peds": float(state.total_peds()),
                "stage_elapsed_s": state.stage_elapsed_s,
                "best_score": best_score,
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        if self.audit is not None:
            self.audit.record(decision)
        return decision


class CorridorCoordinator:
    """Provides advisory green-wave offset bias along a linear arterial corridor."""

    def __init__(
        self,
        intersection_ids: list[str],
        spacing_m: float = 400.0,
        progression_speed_kmh: float = 45.0,
        cycle_s: float = 70.0,
        bias_strength: float = 6.0,
    ) -> None:
        self.intersection_ids = list(intersection_ids)
        self.spacing_m = spacing_m
        self.progression_speed_mps = progression_speed_kmh / 3.6
        self.cycle_s = cycle_s
        self.bias_strength = bias_strength

    def compute_bias(self, intersection_id: str, timestamp_s: float) -> dict[Phase, float]:
        if intersection_id not in self.intersection_ids:
            return {}
        idx = self.intersection_ids.index(intersection_id)
        offset_s = (idx * self.spacing_m) / max(1.0, self.progression_speed_mps)
        phase_pos = ((timestamp_s - offset_s) % self.cycle_s) / self.cycle_s
        # First half of cycle favors EW arterial progression; second half favors NS
        if phase_pos < 0.5:
            return {Phase.EW_THROUGH: self.bias_strength}
        return {Phase.NS_THROUGH: self.bias_strength * 0.5}
