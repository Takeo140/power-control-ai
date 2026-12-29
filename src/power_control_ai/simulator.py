"""Closed-loop dynamic grid simulator for validating controller stability & scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

from .config import GridConfig
from .controller import PowerControlAI
from .models import ActionType, ControlDecision, GridState, Severity, TelemetryStatus


@dataclass(frozen=True)
class SimulationStep:
    t_s: float
    freq_hz: float
    voltage_pu: float
    load_mw: float
    gen_mw: float
    shed_mw: float
    tap_position: int
    severity: str
    primary_action: str


@dataclass
class SimulationResult:
    scenario: str
    config_name: str
    steps: list[SimulationStep] = field(default_factory=list)
    max_freq_dev_hz: float = 0.0
    freq_nadir_hz: float = 50.0
    freq_peak_hz: float = 50.0
    max_voltage_dev_pu: float = 0.0
    total_shed_mwh: float = 0.0
    tap_operations: int = 0
    warning_steps: int = 0
    critical_steps: int = 0
    fault_steps: int = 0
    final_freq_hz: float = 50.0
    final_voltage_pu: float = 1.0

    def summary(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "config_name": self.config_name,
            "num_steps": len(self.steps),
            "max_freq_dev_hz": round(self.max_freq_dev_hz, 4),
            "freq_nadir_hz": round(self.freq_nadir_hz, 4),
            "freq_peak_hz": round(self.freq_peak_hz, 4),
            "max_voltage_dev_pu": round(self.max_voltage_dev_pu, 4),
            "total_shed_mwh": round(self.total_shed_mwh, 4),
            "tap_operations": self.tap_operations,
            "warning_steps": self.warning_steps,
            "critical_steps": self.critical_steps,
            "fault_steps": self.fault_steps,
            "final_freq_hz": round(self.final_freq_hz, 4),
            "final_voltage_pu": round(self.final_voltage_pu, 4),
        }


ScenarioFn = Callable[[int, float, GridConfig], dict[str, Any]]


def _scenario_normal(step: int, t_s: float, cfg: GridConfig) -> dict[str, Any]:
    return {"load_mw": 800.0 + 15.0 * math.sin(t_s / 8.0)}


def _scenario_load_step(step: int, t_s: float, cfg: GridConfig) -> dict[str, Any]:
    return {"load_mw": 800.0 if t_s < 10.0 else 920.0}


def _scenario_gen_trip(step: int, t_s: float, cfg: GridConfig) -> dict[str, Any]:
    out: dict[str, Any] = {"load_mw": 850.0}
    if step == 10:
        out["gen_delta_disturbance_mw"] = -120.0
    return out


def _scenario_voltage_sag(step: int, t_s: float, cfg: GridConfig) -> dict[str, Any]:
    return {
        "load_mw": 820.0,
        "voltage_disturbance_pu": -0.08 if 5.0 <= t_s <= 35.0 else 0.0,
    }


def _scenario_overload(step: int, t_s: float, cfg: GridConfig) -> dict[str, Any]:
    return {"load_mw": 1080.0 if 5.0 <= t_s <= 30.0 else 850.0}


def _scenario_sensor_fault(step: int, t_s: float, cfg: GridConfig) -> dict[str, Any]:
    if 10.0 <= t_s <= 15.0:
        return {"load_mw": 820.0, "telemetry_status": TelemetryStatus.BAD_QUALITY}
    return {"load_mw": 820.0, "telemetry_status": TelemetryStatus.OK}


SCENARIOS: dict[str, ScenarioFn] = {
    "normal": _scenario_normal,
    "load_step": _scenario_load_step,
    "gen_trip": _scenario_gen_trip,
    "voltage_sag": _scenario_voltage_sag,
    "overload": _scenario_overload,
    "sensor_fault": _scenario_sensor_fault,
}


def get_scenario(name: str) -> ScenarioFn:
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Available: {sorted(SCENARIOS)}")
    return SCENARIOS[name]


class GridSimulator:
    """Simplified swing-equation + voltage sensitivity plant model."""

    def __init__(
        self,
        config: GridConfig | None = None,
        inertia_s: float = 5.0,
        damping: float = 2.0,
        tap_step_pu: float = 0.015,
    ) -> None:
        self.config = config or GridConfig.default_50hz()
        self.inertia_s = inertia_s
        self.damping = damping
        self.tap_step_pu = tap_step_pu

    def run(
        self,
        scenario: str = "load_step",
        steps: int = 60,
        dt_s: float = 1.0,
        controller: PowerControlAI | None = None,
    ) -> SimulationResult:
        cfg = self.config
        ctrl = controller or PowerControlAI(config=cfg)
        ctrl.reset()
        fn = get_scenario(scenario)

        freq_hz = cfg.nominal_freq_hz
        voltage_pu = cfg.nominal_voltage_pu
        gen_mw = 800.0
        reactive_mvar = 0.0
        tap = 0
        noncrit_shed = 0.0
        crit_shed = 0.0
        bess_soc = 60.0
        bess_mw = 0.0

        res = SimulationResult(
            scenario=scenario,
            config_name=cfg.name,
            freq_nadir_hz=freq_hz,
            freq_peak_hz=freq_hz,
            final_freq_hz=freq_hz,
            final_voltage_pu=voltage_pu,
        )

        for i in range(steps):
            t_s = i * dt_s
            dist = fn(i, t_s, cfg)
            load_mw = float(dist.get("load_mw", 800.0))
            if "gen_delta_disturbance_mw" in dist:
                gen_mw = max(0.0, gen_mw + float(dist["gen_delta_disturbance_mw"]))
            v_dist = float(dist.get("voltage_disturbance_pu", 0.0))
            t_status = dist.get("telemetry_status", TelemetryStatus.SIMULATED)

            state = GridState(
                freq_hz=freq_hz,
                voltage_pu=voltage_pu,
                load_mw=load_mw,
                gen_mw=gen_mw,
                reactive_mvar=reactive_mvar,
                tap_position=tap,
                noncritical_shed_mw=noncrit_shed,
                critical_shed_mw=crit_shed,
                bess_soc_pct=bess_soc,
                bess_power_mw=bess_mw,
                timestamp_s=t_s,
                telemetry_age_s=0.0,
                telemetry_status=t_status,
            )

            decision: ControlDecision = ctrl.decide(state)
            primary = decision.actions[0].action.value if decision.actions else "hold"

            res.steps.append(
                SimulationStep(
                    t_s=t_s,
                    freq_hz=round(freq_hz, 4),
                    voltage_pu=round(voltage_pu, 4),
                    load_mw=round(load_mw, 2),
                    gen_mw=round(gen_mw, 2),
                    shed_mw=round(noncrit_shed + crit_shed, 2),
                    tap_position=tap,
                    severity=decision.severity.value,
                    primary_action=primary,
                )
            )

            # Metrics accumulation
            f_dev = abs(freq_hz - cfg.nominal_freq_hz)
            res.max_freq_dev_hz = max(res.max_freq_dev_hz, f_dev)
            res.freq_nadir_hz = min(res.freq_nadir_hz, freq_hz)
            res.freq_peak_hz = max(res.freq_peak_hz, freq_hz)
            res.max_voltage_dev_pu = max(res.max_voltage_dev_pu, abs(voltage_pu - cfg.nominal_voltage_pu))
            res.total_shed_mwh += (noncrit_shed + crit_shed) * (dt_s / 3600.0)
            if decision.severity == Severity.WARNING:
                res.warning_steps += 1
            elif decision.severity == Severity.CRITICAL:
                res.critical_steps += 1
            elif decision.severity == Severity.FAULT:
                res.fault_steps += 1

            # Apply control actions to plant model
            gen_cmd = 0.0
            bess_mw = 0.0
            q_cmd = 0.0
            for act in decision.actions:
                if act.action == ActionType.INCREASE_GENERATION and act.mw is not None:
                    gen_cmd += act.mw
                elif act.action == ActionType.DECREASE_GENERATION and act.mw is not None:
                    gen_cmd -= act.mw
                elif act.action == ActionType.DISPATCH_BESS and act.mw is not None:
                    bess_mw += act.mw
                elif act.action == ActionType.CHARGE_BESS and act.mw is not None:
                    bess_mw -= act.mw
                elif act.action == ActionType.RAISE_TAP and act.step is not None:
                    tap = min(cfg.tap_max, tap + act.step)
                    res.tap_operations += 1
                elif act.action == ActionType.LOWER_TAP and act.step is not None:
                    tap = max(cfg.tap_min, tap - act.step)
                    res.tap_operations += 1
                elif act.action == ActionType.INJECT_REACTIVE and act.mvar is not None:
                    q_cmd += act.mvar
                elif act.action == ActionType.ABSORB_REACTIVE and act.mvar is not None:
                    q_cmd -= act.mvar
                elif act.action == ActionType.SHED_NONCRITICAL_LOAD and act.mw is not None:
                    noncrit_shed += act.mw
                elif act.action == ActionType.SHED_CRITICAL_LOAD and act.mw is not None:
                    crit_shed += act.mw
                elif act.action == ActionType.RESTORE_LOAD and act.mw is not None:
                    rest = act.mw
                    from_crit = min(crit_shed, rest)
                    crit_shed -= from_crit
                    noncrit_shed = max(0.0, noncrit_shed - (rest - from_crit))

            # Update plant physics
            gen_mw = max(cfg.min_gen_mw, min(cfg.max_gen_mw, gen_mw + gen_cmd))
            # Update BESS SoC (assume 100 MWh pack)
            bess_soc = max(0.0, min(100.0, bess_soc - (bess_mw * dt_s / 3600.0)))
            reactive_mvar = max(-cfg.max_reactive_mvar, min(cfg.max_reactive_mvar, reactive_mvar + 0.5 * q_cmd))

            eff_load = max(0.0, load_mw - noncrit_shed - crit_shed)
            p_acc_pu = (gen_mw + bess_mw - eff_load) / cfg.rated_capacity_mw
            df_pu = (freq_hz - cfg.nominal_freq_hz) / cfg.nominal_freq_hz
            df_dt = ((p_acc_pu - self.damping * df_pu) / (2.0 * self.inertia_s)) * cfg.nominal_freq_hz
            freq_hz = max(
                cfg.freq_plausible_min_hz + 0.1,
                min(cfg.freq_plausible_max_hz - 0.1, freq_hz + df_dt * dt_s),
            )

            load_v_droop = -0.02 * ((eff_load - 800.0) / 200.0)
            q_v_effect = 0.00025 * reactive_mvar
            tap_v_effect = tap * self.tap_step_pu
            voltage_pu = max(
                0.70,
                min(1.25, cfg.nominal_voltage_pu + load_v_droop + q_v_effect + tap_v_effect + v_dist),
            )

        res.final_freq_hz = freq_hz
        res.final_voltage_pu = voltage_pu
        return res
