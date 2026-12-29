"""Urban 4-way intersection & scenario simulator comparing Fixed-Time vs Adaptive AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

from .config import IntersectionConfig
from .controller import TrafficSignalAI
from .models import (
    Approach,
    ApproachTelemetry,
    ControlMode,
    IntersectionState,
    PHASE_APPROACHES,
    Phase,
    Severity,
    SignalStage,
    TelemetryStatus,
)


@dataclass(frozen=True)
class SimulationStep:
    t_s: float
    phase: str
    stage: str
    mode: str
    queue_ns: float
    queue_ew: float
    total_queue: float
    peds_waiting: int
    served_veh: float
    severity: str


@dataclass
class SimulationResult:
    scenario: str
    controller_name: str
    steps: list[SimulationStep] = field(default_factory=list)
    total_served_veh: float = 0.0
    throughput_vph: float = 0.0
    avg_delay_s_per_veh: float = 0.0
    avg_queue_veh: float = 0.0
    max_queue_veh: float = 0.0
    avg_ped_wait_s: float = 0.0
    phase_switches: int = 0
    safety_violations: int = 0
    evp_clearance_s: float | None = None
    fault_steps: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "controller": self.controller_name,
            "duration_s": len(self.steps),
            "throughput_vph": round(self.throughput_vph, 1),
            "total_served_veh": round(self.total_served_veh, 1),
            "avg_delay_s_per_veh": round(self.avg_delay_s_per_veh, 2),
            "avg_queue_veh": round(self.avg_queue_veh, 2),
            "max_queue_veh": round(self.max_queue_veh, 1),
            "avg_ped_wait_s": round(self.avg_ped_wait_s, 2),
            "phase_switches": self.phase_switches,
            "safety_violations": self.safety_violations,
            "evp_clearance_s": (
                None if self.evp_clearance_s is None else round(self.evp_clearance_s, 1)
            ),
            "fault_steps": self.fault_steps,
        }


ScenarioFn = Callable[[float], dict[str, Any]]


def _sc_normal(t: float) -> dict[str, Any]:
    return {
        "arr": {
            Approach.NORTH: 0.25 + 0.08 * math.sin(t / 40.0),
            Approach.SOUTH: 0.24 + 0.07 * math.sin(t / 45.0),
            Approach.EAST: 0.23 + 0.06 * math.cos(t / 35.0),
            Approach.WEST: 0.22 + 0.06 * math.cos(t / 38.0),
        },
        "ped_rate": 0.10,
    }


def _sc_morning_rush(t: float) -> dict[str, Any]:
    # Heavy asymmetric E-W commute surge peaking mid-window
    surge = 0.35 if 60 <= t <= 240 else 0.08
    return {
        "arr": {
            Approach.NORTH: 0.14,
            Approach.SOUTH: 0.15,
            Approach.EAST: 0.38 + surge,
            Approach.WEST: 0.32 + surge * 0.6,
        },
        "ped_rate": 0.14,
        "transit_bus": {Approach.EAST: (100 <= t <= 125 or 200 <= t <= 220)},
    }


def _sc_evening_rush(t: float) -> dict[str, Any]:
    surge = 0.32 if 40 <= t <= 220 else 0.08
    return {
        "arr": {
            Approach.NORTH: 0.34 + surge,
            Approach.SOUTH: 0.30 + surge * 0.5,
            Approach.EAST: 0.16,
            Approach.WEST: 0.15,
        },
        "ped_rate": 0.18,
    }


def _sc_event_surge(t: float) -> dict[str, Any]:
    return {
        "arr": {
            Approach.NORTH: 0.22,
            Approach.SOUTH: 0.22,
            Approach.EAST: 0.22,
            Approach.WEST: 0.22,
        },
        "ped_rate": 0.45 if 50 <= t <= 200 else 0.12,
    }


def _sc_emergency_vehicle(t: float) -> dict[str, Any]:
    ev_active = 60 <= t <= 85
    return {
        "arr": {
            Approach.NORTH: 0.38,
            Approach.SOUTH: 0.35,
            Approach.EAST: 0.18,
            Approach.WEST: 0.18,
        },
        "ped_rate": 0.10,
        "evp": {Approach.EAST: (ev_active, max(0.0, 85.0 - t))},
    }


def _sc_sensor_fault(t: float) -> dict[str, Any]:
    base = _sc_normal(t)
    if 80 <= t <= 110:
        base["telemetry_status"] = TelemetryStatus.BAD_QUALITY
    return base


def _sc_accident_blockage(t: float) -> dict[str, Any]:
    base = _sc_morning_rush(t)
    base["blocked"] = {Approach.EAST: (90 <= t <= 180)}
    return base


SCENARIOS: dict[str, ScenarioFn] = {
    "normal": _sc_normal,
    "morning_rush": _sc_morning_rush,
    "evening_rush": _sc_evening_rush,
    "event_surge": _sc_event_surge,
    "emergency_vehicle": _sc_emergency_vehicle,
    "sensor_fault": _sc_sensor_fault,
    "accident_blockage": _sc_accident_blockage,
}


def get_scenario(name: str) -> ScenarioFn:
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Available: {sorted(SCENARIOS)}")
    return SCENARIOS[name]


class TrafficSimulator:
    """Discrete-time intersection simulator with saturation flow & spillback."""

    def __init__(
        self,
        config: IntersectionConfig | None = None,
        sat_flow_vps: float = 0.85,
        capacity_veh: float = 60.0,
    ) -> None:
        self.config = config or IntersectionConfig.standard_4way()
        self.sat_flow_vps = sat_flow_vps
        self.capacity_veh = capacity_veh

    def _fixed_time_step(
        self,
        state: IntersectionState,
        cfg: IntersectionConfig,
    ) -> tuple[Phase, SignalStage, Phase | None, ControlMode]:
        if state.stage == SignalStage.YELLOW:
            if state.stage_elapsed_s < cfg.yellow_s:
                return state.current_phase, SignalStage.YELLOW, state.pending_phase, ControlMode.FIXED_TIME
            return Phase.ALL_RED, SignalStage.ALL_RED, state.pending_phase, ControlMode.FIXED_TIME
        if state.stage == SignalStage.ALL_RED:
            if state.stage_elapsed_s < cfg.all_red_s:
                return Phase.ALL_RED, SignalStage.ALL_RED, state.pending_phase, ControlMode.FIXED_TIME
            nxt = state.pending_phase or Phase.NS_THROUGH
            return nxt, SignalStage.GREEN, None, ControlMode.FIXED_TIME

        dur = cfg.fixed_ns_green_s if state.current_phase == Phase.NS_THROUGH else cfg.fixed_ew_green_s
        if state.stage_elapsed_s >= dur:
            nxt = Phase.EW_THROUGH if state.current_phase == Phase.NS_THROUGH else Phase.NS_THROUGH
            return state.current_phase, SignalStage.YELLOW, nxt, ControlMode.FIXED_TIME
        return state.current_phase, SignalStage.GREEN, None, ControlMode.FIXED_TIME

    def run(
        self,
        scenario: str = "morning_rush",
        duration_s: int = 300,
        dt_s: float = 1.0,
        controller: TrafficSignalAI | None = None,
        use_fixed_time: bool = False,
    ) -> SimulationResult:
        cfg = self.config
        fn = get_scenario(scenario)
        ctrl = controller or TrafficSignalAI(config=cfg)
        if not use_fixed_time:
            ctrl.reset()

        queues: dict[Approach, float] = {a: 2.0 for a in Approach}
        peds: dict[Approach, float] = {a: 1.0 for a in Approach}
        ped_wait: dict[Approach, float] = {a: 0.0 for a in Approach}

        cur_phase = Phase.NS_THROUGH
        cur_stage = SignalStage.GREEN
        stage_elapsed = 0.0
        pending_phase: Phase | None = None

        res = SimulationResult(
            scenario=scenario,
            controller_name="fixed_time" if use_fixed_time else "adaptive_ai",
        )

        total_veh_seconds = 0.0
        total_ped_wait_acc = 0.0
        total_ped_count_acc = 0.0
        evp_start_t: float | None = None
        evp_cleared = False

        steps = int(duration_s / dt_s)
        for i in range(steps):
            t_s = i * dt_s
            sc = fn(t_s)
            arr_rates: dict[Approach, float] = sc["arr"]
            ped_rate = float(sc.get("ped_rate", 0.1))
            t_status = sc.get("telemetry_status", TelemetryStatus.SIMULATED)
            blocked_map = sc.get("blocked", {})
            bus_map = sc.get("transit_bus", {})
            evp_map = sc.get("evp", {})

            approaches: dict[Approach, ApproachTelemetry] = {}
            for app in Approach:
                ev_flag, ev_eta = evp_map.get(app, (False, None))
                if ev_flag and evp_start_t is None:
                    evp_start_t = t_s
                approaches[app] = ApproachTelemetry(
                    queue_veh=queues[app],
                    arrival_rate_vps=arr_rates[app],
                    occupancy=min(1.0, queues[app] / self.capacity_veh),
                    ped_waiting=int(peds[app]),
                    ped_max_wait_s=ped_wait[app],
                    downstream_occupancy=min(0.95, 0.2 + 0.45 * (queues[app] / self.capacity_veh)),
                    emergency_vehicle=ev_flag,
                    emergency_eta_s=ev_eta,
                    transit_bus_waiting=bool(bus_map.get(app, False)),
                    transit_delay_s=20.0 if bus_map.get(app, False) else 0.0,
                    lane_blocked=bool(blocked_map.get(app, False)),
                )

            state = IntersectionState(
                intersection_id="SIM-INT-01",
                timestamp_s=t_s,
                current_phase=cur_phase,
                stage=cur_stage,
                stage_elapsed_s=stage_elapsed,
                pending_phase=pending_phase,
                approaches=approaches,
                telemetry_age_s=0.0,
                telemetry_status=t_status,
            )

            prev_phase, prev_stage = cur_phase, cur_stage
            if use_fixed_time:
                nxt_p, nxt_s, nxt_pend, mode = self._fixed_time_step(state, cfg)
                sev = Severity.NORMAL
            else:
                dec = ctrl.decide(state)
                nxt_p, nxt_s, nxt_pend, mode = (
                    dec.next_phase,
                    dec.next_stage,
                    dec.pending_phase,
                    dec.mode,
                )
                sev = dec.severity

            # Safety invariant check: never jump directly between conflicting GREEN phases!
            if (
                prev_stage == SignalStage.GREEN
                and nxt_s == SignalStage.GREEN
                and prev_phase != nxt_p
            ):
                res.safety_violations += 1

            if nxt_p != prev_phase or nxt_s != prev_stage:
                if nxt_s == SignalStage.YELLOW:
                    res.phase_switches += 1
                cur_phase, cur_stage, pending_phase = nxt_p, nxt_s, nxt_pend
                stage_elapsed = 0.0
            else:
                stage_elapsed += dt_s

            # Advance traffic queues
            served_now = 0.0
            served_apps = PHASE_APPROACHES.get(cur_phase, ()) if cur_stage == SignalStage.GREEN else ()
            for app in Approach:
                queues[app] += arr_rates[app] * dt_s
                peds[app] += ped_rate * dt_s
                if app in served_apps:
                    cap = self.sat_flow_vps * (0.45 if blocked_map.get(app, False) else 1.0) * dt_s
                    depart = min(queues[app], cap)
                    queues[app] -= depart
                    served_now += depart
                    # Pedestrians cross safely on parallel through phase
                    if not cfg.enable_ped_scramble:
                        peds[app] = max(0.0, peds[app] - 1.5 * dt_s)
                        ped_wait[app] = 0.0
                    else:
                        ped_wait[app] += dt_s
                else:
                    ped_wait[app] += dt_s

                if cur_phase == Phase.PED_SCRAMBLE and cur_stage == SignalStage.GREEN:
                    peds[app] = max(0.0, peds[app] - 2.5 * dt_s)
                    ped_wait[app] = 0.0

                queues[app] = min(self.capacity_veh, queues[app])
                total_ped_wait_acc += ped_wait[app] * peds[app]
                total_ped_count_acc += peds[app]

            # Record EVP clearance time
            if evp_start_t is not None and not evp_cleared:
                if cur_stage == SignalStage.GREEN and cur_phase == Phase.EW_THROUGH:
                    res.evp_clearance_s = t_s - evp_start_t
                    evp_cleared = True

            q_ns = queues[Approach.NORTH] + queues[Approach.SOUTH]
            q_ew = queues[Approach.EAST] + queues[Approach.WEST]
            tot_q = q_ns + q_ew
            total_veh_seconds += tot_q * dt_s
            res.total_served_veh += served_now
            res.max_queue_veh = max(res.max_queue_veh, tot_q)
            if sev == Severity.FAULT:
                res.fault_steps += 1

            res.steps.append(
                SimulationStep(
                    t_s=t_s,
                    phase=cur_phase.value,
                    stage=cur_stage.value,
                    mode=mode.value,
                    queue_ns=round(q_ns, 2),
                    queue_ew=round(q_ew, 2),
                    total_queue=round(tot_q, 2),
                    peds_waiting=int(sum(peds.values())),
                    served_veh=round(served_now, 2),
                    severity=sev.value,
                )
            )

        hours = max(1e-6, (steps * dt_s) / 3600.0)
        res.throughput_vph = res.total_served_veh / hours
        res.avg_queue_veh = total_veh_seconds / max(1.0, steps * dt_s)
        res.avg_delay_s_per_veh = total_veh_seconds / max(1.0, res.total_served_veh)
        res.avg_ped_wait_s = total_ped_wait_acc / max(1.0, total_ped_count_acc)
        return res


def compare_fixed_vs_ai(
    scenario: str = "morning_rush",
    duration_s: int = 300,
    config: IntersectionConfig | None = None,
) -> dict[str, Any]:
    """Run identical scenario under Fixed-Time and Adaptive AI and compute KPI deltas."""
    sim = TrafficSimulator(config=config)
    fixed = sim.run(scenario=scenario, duration_s=duration_s, use_fixed_time=True)
    ai = sim.run(scenario=scenario, duration_s=duration_s, use_fixed_time=False)

    delay_change_pct = (
        ((ai.avg_delay_s_per_veh - fixed.avg_delay_s_per_veh) / max(1e-6, fixed.avg_delay_s_per_veh)) * 100.0
    )
    queue_change_pct = (
        ((ai.avg_queue_veh - fixed.avg_queue_veh) / max(1e-6, fixed.avg_queue_veh)) * 100.0
    )
    return {
        "scenario": scenario,
        "fixed_time": fixed.summary(),
        "adaptive_ai": ai.summary(),
        "delta": {
            "delay_change_pct": round(delay_change_pct, 1),
            "avg_queue_change_pct": round(queue_change_pct, 1),
            "throughput_diff_vph": round(ai.throughput_vph - fixed.throughput_vph, 1),
        },
    }
