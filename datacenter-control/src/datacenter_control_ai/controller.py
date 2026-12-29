"""Co-optimized compute, cooling/PUE, and power-capping control AI kernel."""

from __future__ import annotations

import time

from .audit import AuditLogger
from .ml import OnlineThermalDemandForecaster, QLearningCoolingAgent
from .config import DataCenterConfig
from .models import (
    ActionType,
    ControlAction,
    ControlDecision,
    DataCenterState,
    Severity,
)
from .safety import SafetyInterlock


class DataCenterControlAI:
    """Practical deterministic co-controller for data center servers, cooling, and power.

    Coordinates:
      - Safety interlocks (thermal runaway, UPS critical drain, E-stop, sensor watchdog)
      - PDU power budget protection (BESS peak shaving, batch throttling, DVFS power cap)
      - Compute autoscaling (CPU + P99 SLA latency) with anti-chattering cooldown
      - Thermal / PUE optimization (free-cooling economizer with hysteresis, CRAC setpoint, fan speed)
    """

    def __init__(
        self,
        config: DataCenterConfig | None = None,
        audit_logger: AuditLogger | None = None,
        rl_agent: QLearningCoolingAgent | None = None,
        forecaster: OnlineThermalDemandForecaster | None = None,
    ) -> None:
        self.config = config or DataCenterConfig.hyperscale_dc()
        self.config.ensure_valid()
        self.safety = SafetyInterlock(self.config)
        self.audit = audit_logger
        self.rl_agent = rl_agent
        self.forecaster = forecaster
        self.last_rl_action_idx: int = 2
        self._last_scale_s: float | None = None

    def reset(self) -> None:
        self._last_scale_s = None

    def decide(self, state: DataCenterState, *, explore: bool = False) -> ControlDecision:
        t0 = time.perf_counter()
        cfg = self.config

        # 1. Safety interlock check
        safety_res = self.safety.check(state)
        actions = list(safety_res.actions)
        warnings = list(safety_res.warnings)
        alerts = list(safety_res.alerts)
        interlocks = list(safety_res.interlocks_triggered)
        severity = safety_res.severity

        if safety_res.bypass_optimizer:
            decision = ControlDecision.create(
                dc_id=state.dc_id,
                config_name=cfg.name,
                severity=severity,
                actions=actions,
                warnings=warnings,
                alerts=alerts,
                interlocks_triggered=interlocks,
                metrics={
                    "pue": state.pue,
                    "total_power_kw": state.total_power_kw,
                    "inlet_temp_c": state.inlet_temp_c,
                    "max_rack_temp_c": state.max_rack_temp_c,
                },
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            if self.audit is not None:
                self.audit.record(decision)
            return decision

        total_kw = state.total_power_kw
        power_ratio = total_kw / state.pdu_capacity_kw
        thermal_critical = state.max_rack_temp_c >= cfg.rack_temp_critical_c
        power_stressed = power_ratio >= cfg.power_cap_ratio
        grid_outage = not state.grid_available

        # ------------------------------------------------------------------
        # 2. Power budget / PDU breaker protection & BESS peak shaving
        # ------------------------------------------------------------------
        if grid_outage and state.ups_soc_pct <= cfg.ups_low_soc_pct:
            severity = Severity.WARNING if severity == Severity.NORMAL else severity
            interlocks.append("ups_low_soc_conserve")
            warnings.append(f"Grid outage with low UPS SoC ({state.ups_soc_pct:.1f}%): conserving power.")
            if not state.batch_throttled:
                actions.append(ControlAction(ActionType.THROTTLE_BATCH_JOBS, priority=10, value=80, unit="%", reason="ups_conservation"))

        if power_ratio >= cfg.power_critical_ratio:
            severity = Severity.CRITICAL
            interlocks.append("pdu_critical_overload")
            alerts.append(f"PDU critical load: {total_kw:.1f} kW ({power_ratio * 100:.1f}% of {state.pdu_capacity_kw:.1f} kW).")
            actions.append(ControlAction(ActionType.SHED_NONCRITICAL_WORKLOAD, priority=8, value=100, unit="%", reason="prevent_breaker_trip"))
            target_it_cap = max(50.0, state.pdu_capacity_kw * cfg.power_cap_ratio - state.cooling_power_kw)
            actions.append(ControlAction(ActionType.SET_POWER_CAP, priority=9, value=target_it_cap, unit="kW", reason="pdu_critical_cap"))
        elif power_ratio >= cfg.power_cap_ratio:
            if severity == Severity.NORMAL:
                severity = Severity.WARNING
            interlocks.append("pdu_power_cap_active")
            excess_kw = total_kw - state.pdu_capacity_kw * cfg.power_warning_ratio
            if state.bess_soc_pct is not None and state.bess_soc_pct > cfg.bess_min_soc_pct:
                shave = min(cfg.bess_max_peak_shave_kw, max(5.0, excess_kw))
                actions.append(ControlAction(ActionType.DISCHARGE_BESS_PEAK_SHAVE, priority=11, value=shave, unit="kW", reason="pdu_peak_shave"))
            if not state.batch_throttled:
                actions.append(ControlAction(ActionType.THROTTLE_BATCH_JOBS, priority=12, value=50, unit="%", reason="pdu_power_cap"))
        elif power_ratio >= cfg.power_warning_ratio:
            if severity == Severity.NORMAL:
                severity = Severity.WARNING
            warnings.append(f"PDU warning: {power_ratio * 100:.1f}% utilization.")
        elif state.batch_throttled and not grid_outage and not thermal_critical and state.max_rack_temp_c < cfg.rack_temp_warning_c:
            actions.append(ControlAction(ActionType.RESTORE_BATCH_JOBS, priority=45, reason="power_and_thermal_margin_restored"))

        # ------------------------------------------------------------------
        # 3. Compute autoscaling (CPU + P99 latency) with cooldown
        # ------------------------------------------------------------------
        cooldown_ok = (
            self._last_scale_s is None
            or (state.timestamp_s - self._last_scale_s) >= cfg.scale_cooldown_s
        )
        need_scale_up = (
            state.cpu_util_pct >= cfg.cpu_scale_up_pct
            or state.p99_latency_ms >= cfg.sla_latency_target_ms
        )
        if state.p99_latency_ms >= cfg.sla_latency_critical_ms:
            if severity == Severity.NORMAL:
                severity = Severity.WARNING
            warnings.append(f"SLA P99 latency critical: {state.p99_latency_ms:.1f} ms >= {cfg.sla_latency_critical_ms:.1f} ms.")

        if (
            cooldown_ok
            and need_scale_up
            and state.active_nodes < state.total_nodes
            and not power_stressed
            and not thermal_critical
            and not grid_outage
        ):
            pressure = max(
                (state.cpu_util_pct - cfg.cpu_scale_up_pct) / 20.0,
                (state.p99_latency_ms - cfg.sla_latency_target_ms) / 50.0,
                0.2,
            )
            step = min(
                cfg.scale_step_max_nodes,
                state.total_nodes - state.active_nodes,
                max(1, int(round(pressure * 4))),
            )
            actions.append(
                ControlAction(
                    ActionType.SCALE_UP_NODES,
                    priority=20,
                    value=step,
                    unit="nodes",
                    reason=f"cpu={state.cpu_util_pct:.1f}%, p99={state.p99_latency_ms:.1f}ms",
                )
            )
            self._last_scale_s = state.timestamp_s
        elif (
            cooldown_ok
            and state.cpu_util_pct <= cfg.cpu_scale_down_pct
            and state.p99_latency_ms < cfg.sla_latency_target_ms * 0.75
            and state.active_nodes > cfg.min_active_nodes
            and state.batch_queue_pct < 30.0
        ):
            step = min(
                max(1, cfg.scale_step_max_nodes // 2),
                state.active_nodes - cfg.min_active_nodes,
                max(1, int(round((cfg.cpu_scale_down_pct - state.cpu_util_pct) / 10.0))),
            )
            actions.append(
                ControlAction(
                    ActionType.SCALE_DOWN_NODES,
                    priority=25,
                    value=step,
                    unit="nodes",
                    reason=f"low_util (cpu={state.cpu_util_pct:.1f}%, p99={state.p99_latency_ms:.1f}ms)",
                )
            )
            self._last_scale_s = state.timestamp_s

        # ------------------------------------------------------------------
        # 4. Thermal & PUE optimization (economizer, CRAC setpoint, fan speed)
        # ------------------------------------------------------------------
        if not thermal_critical:
            # Free-cooling economizer with hysteresis
            if not state.free_cooling_active and state.ambient_temp_c <= cfg.free_cooling_ambient_max_c:
                actions.append(
                    ControlAction(
                        ActionType.ENABLE_FREE_COOLING,
                        priority=30,
                        reason=f"ambient={state.ambient_temp_c:.1f}C <= {cfg.free_cooling_ambient_max_c:.1f}C",
                    )
                )
            elif (
                state.free_cooling_active
                and state.ambient_temp_c >= cfg.free_cooling_ambient_max_c + cfg.free_cooling_hysteresis_c
            ):
                actions.append(
                    ControlAction(
                        ActionType.DISABLE_FREE_COOLING,
                        priority=30,
                        reason=f"ambient={state.ambient_temp_c:.1f}C too warm for economizer",
                    )
                )

            # Optional ML layer: online CPU/thermal forecast + Q-learning CRAC/fan bias
            rl_crac_delta = 0.0
            rl_fan_offset = 0.0
            if self.forecaster is not None:
                pred_cpu, pred_temp = self.forecaster.observe(state.cpu_util_pct, state.max_rack_temp_c)
            else:
                pred_cpu, pred_temp = state.cpu_util_pct, state.max_rack_temp_c
            if self.rl_agent is not None:
                s_key = self.rl_agent.discretize(state, pred_cpu, pred_temp)
                self.last_rl_action_idx, (rl_crac_delta, rl_fan_offset) = self.rl_agent.select_action(s_key, explore=explore)

            # Adjust CRAC supply-air setpoint smoothly toward ASHRAE-safe optimum
            rack_hot = state.max_rack_temp_c >= cfg.rack_temp_warning_c
            temp_err = state.inlet_temp_c - cfg.target_inlet_temp_c
            if rack_hot:
                new_sp = max(cfg.crac_setpoint_min_c, state.crac_setpoint_c - 1.5)
            elif temp_err > 1.0:
                new_sp = max(cfg.crac_setpoint_min_c, state.crac_setpoint_c - 0.8)
            elif temp_err < -1.0 and state.max_rack_temp_c < cfg.rack_temp_warning_c - 3.0:
                # Raise setpoint slightly to save chiller energy & improve PUE
                new_sp = min(cfg.crac_setpoint_max_c, state.crac_setpoint_c + 0.5)
            else:
                new_sp = state.crac_setpoint_c

            new_sp = max(cfg.crac_setpoint_min_c, min(cfg.crac_setpoint_max_c, new_sp + rl_crac_delta))
            if abs(new_sp - state.crac_setpoint_c) >= 0.4:
                actions.append(
                    ControlAction(
                        ActionType.SET_CRAC_SETPOINT,
                        priority=32,
                        value=round(new_sp, 1),
                        unit="C",
                        reason=f"inlet={state.inlet_temp_c:.1f}C, max_rack={state.max_rack_temp_c:.1f}C",
                    )
                )

            # Proportional fan speed balancing thermal safety and cube-law fan energy
            thermal_load_factor = max(0.0, min(1.0, (state.it_power_kw / max(1.0, state.pdu_capacity_kw * 0.8))))
            target_fan = cfg.fan_speed_min_pct + thermal_load_factor * 45.0
            if temp_err > 0:
                target_fan += temp_err * 8.0
            if rack_hot:
                target_fan = max(target_fan, 85.0)
            target_fan = max(cfg.fan_speed_min_pct, min(cfg.fan_speed_max_pct, target_fan + rl_fan_offset))
            if abs(target_fan - state.fan_speed_pct) >= 4.0:
                actions.append(
                    ControlAction(
                        ActionType.SET_FAN_SPEED,
                        priority=34,
                        value=round(target_fan, 1),
                        unit="%",
                        reason=f"optimize_airflow_pue (it={state.it_power_kw:.0f}kW)",
                    )
                )

        if not actions:
            actions.append(ControlAction(ActionType.HOLD, priority=100, reason="optimal_envelope"))

        decision = ControlDecision.create(
            dc_id=state.dc_id,
            config_name=cfg.name,
            severity=severity,
            actions=actions,
            warnings=warnings,
            alerts=alerts,
            interlocks_triggered=interlocks,
            metrics={
                "pue": state.pue,
                "total_power_kw": total_kw,
                "power_ratio": power_ratio,
                "cpu_util_pct": state.cpu_util_pct,
                "p99_latency_ms": state.p99_latency_ms,
                "inlet_temp_c": state.inlet_temp_c,
                "max_rack_temp_c": state.max_rack_temp_c,
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        if self.audit is not None:
            self.audit.record(decision)
        return decision
