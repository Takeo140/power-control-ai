"""Closed-loop data center thermal, power, and compute simulator & baseline benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

from .config import DataCenterConfig
from .controller import DataCenterControlAI
from .models import ActionType, DataCenterState, Severity, TelemetryStatus


@dataclass(frozen=True)
class SimulationStep:
    t_s: float
    active_nodes: int
    cpu_util_pct: float
    p99_latency_ms: float
    it_power_kw: float
    cooling_power_kw: float
    pue: float
    inlet_temp_c: float
    max_rack_temp_c: float
    free_cooling: bool
    severity: str


@dataclass
class SimulationResult:
    scenario: str
    controller_name: str
    steps: list[SimulationStep] = field(default_factory=list)
    avg_pue: float = 0.0
    total_energy_kwh: float = 0.0
    avg_latency_ms: float = 0.0
    sla_violation_steps: int = 0
    peak_rack_temp_c: float = 0.0
    thermal_critical_steps: int = 0
    breaker_overload_steps: int = 0
    fault_steps: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "controller": self.controller_name,
            "steps": len(self.steps),
            "avg_pue": round(self.avg_pue, 4),
            "total_energy_kwh": round(self.total_energy_kwh, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "sla_violation_steps": self.sla_violation_steps,
            "peak_rack_temp_c": round(self.peak_rack_temp_c, 2),
            "thermal_critical_steps": self.thermal_critical_steps,
            "breaker_overload_steps": self.breaker_overload_steps,
            "fault_steps": self.fault_steps,
        }


ScenarioFn = Callable[[float], dict[str, Any]]


def _sc_normal(t: float) -> dict[str, Any]:
    return {
        "demand": 42.0 + 8.0 * math.sin(t / 30.0),
        "ambient_c": 13.0 + 2.0 * math.cos(t / 50.0),
        "grid_ok": True,
    }


def _sc_traffic_spike(t: float) -> dict[str, Any]:
    spike = 36.0 if 30 <= t <= 150 else 0.0
    return {
        "demand": 40.0 + spike,
        "ambient_c": 15.0,
        "grid_ok": True,
    }


def _sc_heatwave(t: float) -> dict[str, Any]:
    return {
        "demand": 58.0 + 10.0 * math.sin(t / 25.0),
        "ambient_c": 34.0 if 20 <= t <= 180 else 22.0,
        "grid_ok": True,
    }


def _sc_power_outage(t: float) -> dict[str, Any]:
    return {
        "demand": 52.0,
        "ambient_c": 14.0,
        "grid_ok": not (40 <= t <= 140),
    }


def _sc_sensor_fault(t: float) -> dict[str, Any]:
    return {
        "demand": 48.0,
        "ambient_c": 14.0,
        "grid_ok": True,
        "telemetry_status": TelemetryStatus.BAD_QUALITY if (50 <= t <= 80) else TelemetryStatus.OK,
    }


SCENARIOS: dict[str, ScenarioFn] = {
    "normal": _sc_normal,
    "traffic_spike": _sc_traffic_spike,
    "heatwave": _sc_heatwave,
    "power_outage": _sc_power_outage,
    "sensor_fault": _sc_sensor_fault,
}


def get_scenario(name: str) -> ScenarioFn:
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Available: {sorted(SCENARIOS)}")
    return SCENARIOS[name]


class DataCenterSimulator:
    """Simplified coupled compute + cooling + power physics simulator."""

    def __init__(self, config: DataCenterConfig | None = None) -> None:
        self.config = config or DataCenterConfig.hyperscale_dc()

    def run(
        self,
        scenario: str = "normal",
        duration_s: int = 240,
        dt_s: float = 2.0,
        use_static_baseline: bool = False,
        controller: DataCenterControlAI | None = None,
    ) -> SimulationResult:
        cfg = self.config
        fn = get_scenario(scenario)
        ctrl = controller or DataCenterControlAI(config=cfg)
        if not use_static_baseline:
            ctrl.reset()

        total_nodes = 120
        pdu_cap_kw = 650.0
        active_nodes = 95 if use_static_baseline else 72
        crac_sp = 18.0 if use_static_baseline else 21.0
        fan_pct = 85.0 if use_static_baseline else 55.0
        free_cooling = False
        batch_throttled = False
        inlet_temp = 21.5
        max_rack_temp = 26.0
        ups_soc = 98.0
        bess_soc = 75.0

        res = SimulationResult(
            scenario=scenario,
            controller_name="static_baseline" if use_static_baseline else "adaptive_ai",
        )
        pue_sum = 0.0
        lat_sum = 0.0

        steps = int(duration_s / dt_s)
        for i in range(steps):
            t_s = i * dt_s
            sc = fn(t_s)
            demand_units = float(sc["demand"])
            ambient_c = float(sc["ambient_c"])
            grid_ok = bool(sc["grid_ok"])
            t_status = sc.get("telemetry_status", TelemetryStatus.SIMULATED)

            effective_demand = demand_units * (0.72 if batch_throttled else 1.0)
            cpu_util = max(5.0, min(99.0, (effective_demand / max(1, active_nodes)) * 100.0))
            p99_lat = 25.0 + 0.014 * (cpu_util ** 2)

            # IT power scales with active nodes (idle floor) + CPU dynamic power
            it_power_kw = active_nodes * (1.8 + 2.6 * (cpu_util / 100.0))

            # Cooling power: cube law for fans + chiller COP (reduced when free-cooling active)
            fan_power_kw = 55.0 * ((fan_pct / 100.0) ** 3)
            ambient_lift = max(1.0, ambient_c - crac_sp + 6.0)
            chiller_factor = 0.06 if free_cooling else (0.18 + 0.012 * ambient_lift)
            cooling_power_kw = fan_power_kw + it_power_kw * chiller_factor
            bess_shave_kw = 0.0

            state = DataCenterState(
                dc_id="SIM-DC-01",
                timestamp_s=t_s,
                active_nodes=active_nodes,
                total_nodes=total_nodes,
                cpu_util_pct=cpu_util,
                p99_latency_ms=p99_lat,
                batch_queue_pct=35.0 if batch_throttled else 18.0,
                batch_throttled=batch_throttled,
                it_power_kw=it_power_kw,
                cooling_power_kw=cooling_power_kw,
                pdu_capacity_kw=pdu_cap_kw,
                grid_available=grid_ok,
                ups_soc_pct=ups_soc,
                bess_soc_pct=bess_soc,
                inlet_temp_c=inlet_temp,
                max_rack_temp_c=max_rack_temp,
                ambient_temp_c=ambient_c,
                crac_setpoint_c=crac_sp,
                fan_speed_pct=fan_pct,
                free_cooling_active=free_cooling,
                telemetry_age_s=0.0,
                telemetry_status=t_status,
            )

            if use_static_baseline:
                sev = Severity.WARNING if max_rack_temp >= cfg.rack_temp_warning_c else Severity.NORMAL
            else:
                dec = ctrl.decide(state)
                sev = dec.severity
                for act in dec.actions:
                    if act.action == ActionType.SCALE_UP_NODES and act.value is not None:
                        active_nodes = min(total_nodes, active_nodes + int(act.value))
                    elif act.action == ActionType.SCALE_DOWN_NODES and act.value is not None:
                        active_nodes = max(cfg.min_active_nodes, active_nodes - int(act.value))
                    elif act.action == ActionType.SET_CRAC_SETPOINT and act.value is not None:
                        crac_sp = float(act.value)
                    elif act.action == ActionType.SET_FAN_SPEED and act.value is not None:
                        fan_pct = float(act.value)
                    elif act.action == ActionType.ACTIVATE_EMERGENCY_COOLING:
                        fan_pct = 100.0
                        crac_sp = cfg.crac_setpoint_min_c
                    elif act.action == ActionType.ENABLE_FREE_COOLING:
                        free_cooling = True
                    elif act.action == ActionType.DISABLE_FREE_COOLING:
                        free_cooling = False
                    elif act.action == ActionType.THROTTLE_BATCH_JOBS:
                        batch_throttled = True
                    elif act.action == ActionType.SHED_NONCRITICAL_WORKLOAD:
                        batch_throttled = True
                    elif act.action == ActionType.RESTORE_BATCH_JOBS:
                        batch_throttled = False
                    elif act.action == ActionType.DISCHARGE_BESS_PEAK_SHAVE and act.value is not None:
                        bess_shave_kw = float(act.value)
                        bess_soc = max(0.0, bess_soc - (bess_shave_kw * dt_s / 3600.0))

            # Update thermal physics
            cooling_effect = (100.0 - fan_pct) * 0.04
            target_inlet = crac_sp + (0.008 * it_power_kw) + (0.12 * max(0.0, ambient_c - 22.0)) - (1.2 if free_cooling else 0.0)
            inlet_temp = inlet_temp + 0.25 * (target_inlet - inlet_temp)
            rack_rise = 3.0 + 0.06 * cpu_util + cooling_effect
            max_rack_temp = max_rack_temp + 0.30 * ((inlet_temp + rack_rise) - max_rack_temp)

            # Update UPS battery during outage
            if not grid_ok:
                ups_soc = max(0.0, ups_soc - ((it_power_kw + cooling_power_kw) * dt_s / 18000.0) * 100.0)
            else:
                ups_soc = min(100.0, ups_soc + 0.2 * dt_s)

            net_power_kw = max(0.0, it_power_kw + cooling_power_kw - bess_shave_kw)
            pue = (it_power_kw + cooling_power_kw) / max(1.0, it_power_kw)
            res.total_energy_kwh += net_power_kw * (dt_s / 3600.0)
            pue_sum += pue
            lat_sum += p99_lat
            res.peak_rack_temp_c = max(res.peak_rack_temp_c, max_rack_temp)

            if p99_lat > cfg.sla_latency_target_ms:
                res.sla_violation_steps += 1
            if max_rack_temp >= cfg.rack_temp_critical_c:
                res.thermal_critical_steps += 1
            if net_power_kw > pdu_cap_kw:
                res.breaker_overload_steps += 1
            if sev == Severity.FAULT:
                res.fault_steps += 1

            res.steps.append(
                SimulationStep(
                    t_s=t_s,
                    active_nodes=active_nodes,
                    cpu_util_pct=round(cpu_util, 1),
                    p99_latency_ms=round(p99_lat, 1),
                    it_power_kw=round(it_power_kw, 1),
                    cooling_power_kw=round(cooling_power_kw, 1),
                    pue=round(pue, 4),
                    inlet_temp_c=round(inlet_temp, 2),
                    max_rack_temp_c=round(max_rack_temp, 2),
                    free_cooling=free_cooling,
                    severity=sev.value,
                )
            )

        n = max(1, len(res.steps))
        res.avg_pue = pue_sum / n
        res.avg_latency_ms = lat_sum / n
        return res


def compare_static_vs_ai(
    scenario: str = "normal",
    duration_s: int = 240,
    config: DataCenterConfig | None = None,
) -> dict[str, Any]:
    sim = DataCenterSimulator(config=config)
    static = sim.run(scenario=scenario, duration_s=duration_s, use_static_baseline=True)
    ai = sim.run(scenario=scenario, duration_s=duration_s, use_static_baseline=False)
    energy_pct = ((ai.total_energy_kwh - static.total_energy_kwh) / max(1e-6, static.total_energy_kwh)) * 100.0
    pue_diff = ai.avg_pue - static.avg_pue
    return {
        "scenario": scenario,
        "static_baseline": static.summary(),
        "adaptive_ai": ai.summary(),
        "delta": {
            "energy_change_pct": round(energy_pct, 1),
            "pue_diff": round(pue_diff, 4),
        },
    }
