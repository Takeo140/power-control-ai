"""Closed-loop hybrid control kernel: droop + PI AGC, Volt-VAR/OLTC, BESS, load shedding."""

from __future__ import annotations

import time

from .audit import AuditLogger
from .ml import OnlineLoadForecaster, PowerQLearningAgent
from .config import GridConfig
from .models import (
    ActionType,
    ControlAction,
    ControlDecision,
    GeneratorUnit,
    GridState,
    Severity,
)
from .safety import SafetyInterlock


class PowerControlAI:
    """Production-grade deterministic control kernel for simulation and advisory use.

    Combines:
      - Safety interlock layer (E-stop, manual override, stale/bad telemetry, plausibility)
      - Primary frequency droop + secondary PI AGC with anti-windup and ramp limiting
      - Optional BESS fast frequency response respecting SoC limits
      - Multi-unit proportional generation dispatch when unit telemetry is provided
      - Volt-VAR control (continuous Q compensation + discrete OLTC tap with hysteresis & cooldown)
      - Tiered overload / UFLS load shedding with safe restoration hysteresis
      - Structured audit logging
    """

    def __init__(
        self,
        config: GridConfig | None = None,
        audit_logger: AuditLogger | None = None,
        rl_agent: PowerQLearningAgent | None = None,
        load_forecaster: OnlineLoadForecaster | None = None,
    ) -> None:
        self.config = config or GridConfig.default_50hz()
        self.config.ensure_valid()
        self.safety = SafetyInterlock(self.config)
        self.audit = audit_logger
        self.rl_agent = rl_agent
        self.load_forecaster = load_forecaster
        self.last_rl_action_idx: int = 2
        self._freq_integral_mw: float = 0.0
        self._last_timestamp_s: float | None = None
        self._last_tap_change_s: float | None = None
        self._voltage_bias_active: int = 0  # -1 low, 0 normal, +1 high (for hysteresis)

    def reset(self) -> None:
        """Reset internal controller memory (integrator, cooldowns, safety history)."""
        self.safety.reset()
        self._freq_integral_mw = 0.0
        self._last_timestamp_s = None
        self._last_tap_change_s = None
        self._voltage_bias_active = 0

    def _compute_dt(self, state: GridState) -> float:
        if self._last_timestamp_s is None:
            return self.config.default_dt_s
        dt = state.timestamp_s - self._last_timestamp_s
        if dt <= 0:
            return self.config.default_dt_s
        return min(dt, 60.0)

    def _dispatch_units(
        self,
        units: tuple[GeneratorUnit, ...],
        delta_mw: float,
        dt: float,
        increase: bool,
    ) -> list[tuple[str, float]]:
        """Distribute active power adjustment proportionally by unit headroom & ramp limits."""
        allocations: list[tuple[str, float]] = []
        target = abs(delta_mw)
        if not units or target <= 0:
            return allocations

        capacities: list[tuple[GeneratorUnit, float]] = []
        for u in units:
            ramp_cap = u.max_ramp_mw_per_s * dt
            room = u.headroom_up() if increase else u.headroom_down()
            cap = min(room, ramp_cap)
            if cap > 0:
                capacities.append((u, cap))

        total_cap = sum(cap for _, cap in capacities)
        if total_cap <= 0:
            return allocations

        remaining = min(target, total_cap)
        for u, cap in capacities:
            share = remaining * (cap / total_cap)
            if share > 0.1:
                allocations.append((u.unit_id, share))
        return allocations

    def decide(self, state: GridState, *, explore: bool = False) -> ControlDecision:
        t0 = time.perf_counter()
        cfg = self.config
        dt = self._compute_dt(state)

        safety_res = self.safety.check(state)
        actions = list(safety_res.actions)
        warnings = list(safety_res.warnings)
        alerts = list(safety_res.alerts)
        interlocks = list(safety_res.interlocks_triggered)
        severity = safety_res.severity

        if safety_res.bypass_controller:
            # Decay integrator gently during hold/fault to prevent windup on recovery
            self._freq_integral_mw *= 0.5
            latency_ms = (time.perf_counter() - t0) * 1000.0
            decision = ControlDecision.create(
                config_name=cfg.name,
                severity=severity,
                state=state,
                actions=actions,
                warnings=warnings,
                alerts=alerts,
                interlocks_triggered=interlocks,
                metrics={
                    "dt_s": dt,
                    "freq_error_hz": 0.0,
                    "imbalance_mw": 0.0,
                },
                latency_ms=latency_ms,
            )
            if self.audit is not None:
                self.audit.record(decision)
            return decision

        effective_load = max(0.0, state.load_mw - state.noncritical_shed_mw - state.critical_shed_mw)
        imbalance_mw = effective_load - (state.gen_mw + state.bess_power_mw)
        freq_err_hz = cfg.nominal_freq_hz - state.freq_hz  # positive when frequency is LOW

        # ------------------------------------------------------------------
        # 1. Active power / Frequency control (droop + PI + ramp limit)
        # ------------------------------------------------------------------
        freq_outside_deadband = abs(freq_err_hz) > cfg.freq_deadband_hz
        imbalance_outside_deadband = abs(imbalance_mw) > cfg.imbalance_deadband_mw

        raw_delta_mw = 0.0
        if freq_outside_deadband or imbalance_outside_deadband:
            droop_mw = cfg.droop_mw_per_hz * freq_err_hz if freq_outside_deadband else 0.0
            # Anti-windup PI on power-equivalent error
            ace_mw = imbalance_mw + droop_mw
            candidate_integral = self._freq_integral_mw + cfg.pi_ki * ace_mw * dt
            # Clamp integral term
            self._freq_integral_mw = max(
                -cfg.pi_integral_limit_mw,
                min(cfg.pi_integral_limit_mw, candidate_integral),
            )
            raw_delta_mw = cfg.pi_kp * ace_mw + self._freq_integral_mw
        else:
            # Slow leak inside deadband to prevent drift
            self._freq_integral_mw *= 0.9

        # Optional ML layer: online load forecast + Q-learning proactive bias (strictly clamped below)
        rl_bias_mw = 0.0
        pred_load_mw = state.load_mw
        if self.load_forecaster is not None:
            pred_load_mw = self.load_forecaster.observe_and_update(state.load_mw)
            raw_delta_mw += 0.25 * (pred_load_mw - state.load_mw)
        if self.rl_agent is not None:
            s_key = self.rl_agent.discretize(state, cfg, pred_load_mw)
            self.last_rl_action_idx, rl_bias_mw = self.rl_agent.select_action(s_key, explore=explore)
            raw_delta_mw += rl_bias_mw

        # Enforce step and ramp-rate limits
        max_delta = min(cfg.max_step_mw, cfg.max_ramp_mw_per_s * dt)
        cmd_delta_mw = max(-max_delta, min(max_delta, raw_delta_mw))

        # Respect overall plant generation bounds
        if cmd_delta_mw > 0:
            headroom = max(0.0, cfg.max_gen_mw - state.gen_mw)
            cmd_delta_mw = min(cmd_delta_mw, headroom)
        elif cmd_delta_mw < 0:
            headroom = max(0.0, state.gen_mw - cfg.min_gen_mw)
            cmd_delta_mw = -min(-cmd_delta_mw, headroom)

        # Optional BESS fast frequency response
        bess_mw = 0.0
        if (
            cfg.bess_enabled
            and state.bess_soc_pct is not None
            and abs(freq_err_hz) >= cfg.bess_trigger_hz
        ):
            if freq_err_hz > 0 and state.bess_soc_pct > cfg.bess_min_soc_pct:
                bess_mw = min(cfg.bess_max_mw, max(0.0, cmd_delta_mw * 0.5 + freq_err_hz * 60.0))
                actions.append(
                    ControlAction(
                        action=ActionType.DISPATCH_BESS,
                        priority=15,
                        mw=bess_mw,
                        reason=f"fast_freq_support (df={-freq_err_hz:+.3f} Hz, SoC={state.bess_soc_pct:.1f}%)",
                    )
                )
            elif freq_err_hz < 0 and state.bess_soc_pct < cfg.bess_max_soc_pct:
                bess_mw = -min(cfg.bess_max_mw, max(0.0, -cmd_delta_mw * 0.5 - freq_err_hz * 60.0))
                actions.append(
                    ControlAction(
                        action=ActionType.CHARGE_BESS,
                        priority=15,
                        mw=abs(bess_mw),
                        reason=f"absorb_excess_freq (df={-freq_err_hz:+.3f} Hz, SoC={state.bess_soc_pct:.1f}%)",
                    )
                )

        if abs(cmd_delta_mw) >= 1.0:
            increase = cmd_delta_mw > 0
            action_type = ActionType.INCREASE_GENERATION if increase else ActionType.DECREASE_GENERATION
            reason = (
                f"freq_err={-freq_err_hz:+.3f}Hz, imbalance={imbalance_mw:+.1f}MW"
            )
            if state.units:
                unit_allocs = self._dispatch_units(state.units, cmd_delta_mw, dt, increase)
                if unit_allocs:
                    for unit_id, share in unit_allocs:
                        actions.append(
                            ControlAction(
                                action=action_type,
                                priority=20,
                                mw=share,
                                target_unit=unit_id,
                                reason=reason,
                            )
                        )
                else:
                    warnings.append("No controllable generation unit headroom available.")
            else:
                actions.append(
                    ControlAction(
                        action=action_type,
                        priority=20,
                        mw=abs(cmd_delta_mw),
                        reason=reason,
                    )
                )

            if abs(freq_err_hz) >= cfg.freq_normal_band_hz and severity == Severity.NORMAL:
                severity = Severity.WARNING

        # ------------------------------------------------------------------
        # 2. Voltage / Volt-VAR control (reactive Q + OLTC tap with hysteresis)
        # ------------------------------------------------------------------
        v_err = cfg.nominal_voltage_pu - state.voltage_pu
        if abs(v_err) > cfg.voltage_deadband_pu:
            q_cmd = max(-cfg.max_reactive_mvar, min(cfg.max_reactive_mvar, cfg.reactive_gain_mvar_per_pu * v_err))
            if abs(q_cmd) >= 2.0:
                if q_cmd > 0:
                    actions.append(
                        ControlAction(
                            action=ActionType.INJECT_REACTIVE,
                            priority=30,
                            mvar=q_cmd,
                            reason=f"voltage_support (V={state.voltage_pu:.3f} pu)",
                        )
                    )
                else:
                    actions.append(
                        ControlAction(
                            action=ActionType.ABSORB_REACTIVE,
                            priority=30,
                            mvar=abs(q_cmd),
                            reason=f"voltage_suppression (V={state.voltage_pu:.3f} pu)",
                        )
                    )

        # Hysteresis state for OLTC tap switching
        if state.voltage_pu < cfg.voltage_low_pu:
            self._voltage_bias_active = -1
        elif state.voltage_pu > cfg.voltage_high_pu:
            self._voltage_bias_active = 1
        elif (
            self._voltage_bias_active == -1
            and state.voltage_pu >= cfg.voltage_low_pu + cfg.voltage_hysteresis_pu
        ):
            self._voltage_bias_active = 0
        elif (
            self._voltage_bias_active == 1
            and state.voltage_pu <= cfg.voltage_high_pu - cfg.voltage_hysteresis_pu
        ):
            self._voltage_bias_active = 0

        cooldown_ok = (
            self._last_tap_change_s is None
            or (state.timestamp_s - self._last_tap_change_s) >= cfg.tap_cooldown_s
        )
        if self._voltage_bias_active == -1:
            if severity == Severity.NORMAL:
                severity = Severity.WARNING
            if cooldown_ok and state.tap_position < cfg.tap_max:
                actions.append(
                    ControlAction(
                        action=ActionType.RAISE_TAP,
                        priority=32,
                        step=1,
                        reason=f"undervoltage (V={state.voltage_pu:.3f} pu)",
                    )
                )
                self._last_tap_change_s = state.timestamp_s
            elif state.tap_position >= cfg.tap_max:
                warnings.append("OLTC tap at upper limit; reactive compensation only.")
        elif self._voltage_bias_active == 1:
            if severity == Severity.NORMAL:
                severity = Severity.WARNING
            if cooldown_ok and state.tap_position > cfg.tap_min:
                actions.append(
                    ControlAction(
                        action=ActionType.LOWER_TAP,
                        priority=32,
                        step=1,
                        reason=f"overvoltage (V={state.voltage_pu:.3f} pu)",
                    )
                )
                self._last_tap_change_s = state.timestamp_s
            elif state.tap_position <= cfg.tap_min:
                warnings.append("OLTC tap at lower limit; reactive compensation only.")

        # ------------------------------------------------------------------
        # 3. Overload / UFLS load shedding & restoration
        # ------------------------------------------------------------------
        overload_mw = effective_load - cfg.overload_limit_mw
        if effective_load >= cfg.overload_critical_mw:
            severity = Severity.CRITICAL
            interlocks.append("overload_critical")
            alerts.append(
                f"Critical overload: effective load {effective_load:.1f} MW >= {cfg.overload_critical_mw:.1f} MW."
            )
        elif effective_load >= cfg.overload_warning_mw and severity == Severity.NORMAL:
            severity = Severity.WARNING
            warnings.append(
                f"Load warning: effective load {effective_load:.1f} MW >= {cfg.overload_warning_mw:.1f} MW."
            )

        shed_needed = max(0.0, overload_mw)
        # Under-frequency load shedding (UFLS) trigger
        if state.freq_hz <= cfg.nominal_freq_hz - cfg.freq_warning_band_hz and imbalance_mw > 20.0:
            ufls_mw = min(cfg.max_shed_step_mw, imbalance_mw * 0.5)
            shed_needed = max(shed_needed, ufls_mw)
            interlocks.append("ufls_active")
            if severity == Severity.NORMAL:
                severity = Severity.WARNING

        if shed_needed > 0.5:
            noncrit_step = min(cfg.max_shed_step_mw, shed_needed)
            actions.append(
                ControlAction(
                    action=ActionType.SHED_NONCRITICAL_LOAD,
                    priority=10,
                    mw=noncrit_step,
                    reason=(
                        f"overload/ufls (eff_load={effective_load:.1f}MW, "
                        f"limit={cfg.overload_limit_mw:.1f}MW, f={state.freq_hz:.3f}Hz)"
                    ),
                )
            )
            remaining_overload = shed_needed - noncrit_step
            if (
                remaining_overload > 0.5
                and (
                    effective_load >= cfg.overload_critical_mw
                    or state.freq_hz <= cfg.nominal_freq_hz - cfg.freq_critical_band_hz
                )
            ):
                crit_step = min(cfg.max_shed_step_mw * cfg.critical_shed_ratio, remaining_overload)
                actions.append(
                    ControlAction(
                        action=ActionType.SHED_CRITICAL_LOAD,
                        priority=11,
                        mw=crit_step,
                        reason="critical_overload_last_resort",
                    )
                )
                severity = Severity.CRITICAL
                alerts.append(f"Critical load shed advised: {crit_step:.1f} MW.")
        elif (
            (state.noncritical_shed_mw > 0 or state.critical_shed_mw > 0)
            and effective_load < cfg.overload_limit_mw - cfg.load_restore_margin_mw
            and abs(freq_err_hz) < cfg.freq_normal_band_hz
        ):
            # Restore critical load first, then non-critical, in controlled steps
            total_shed = state.critical_shed_mw + state.noncritical_shed_mw
            safe_margin = (cfg.overload_limit_mw - cfg.load_restore_margin_mw) - effective_load
            restore_mw = min(total_shed, max(0.0, safe_margin), cfg.max_shed_step_mw * 0.5)
            if restore_mw >= 1.0:
                actions.append(
                    ControlAction(
                        action=ActionType.RESTORE_LOAD,
                        priority=40,
                        mw=restore_mw,
                        reason="margin_recovered_safe_restore",
                    )
                )

        # ------------------------------------------------------------------
        # 4. Default HOLD action when nothing else is required
        # ------------------------------------------------------------------
        if not actions:
            actions.append(
                ControlAction(
                    action=ActionType.HOLD,
                    priority=100,
                    reason="within bands",
                )
            )

        self._last_timestamp_s = state.timestamp_s
        latency_ms = (time.perf_counter() - t0) * 1000.0

        decision = ControlDecision.create(
            config_name=cfg.name,
            severity=severity,
            state=state,
            actions=actions,
            warnings=warnings,
            alerts=alerts,
            interlocks_triggered=interlocks,
            metrics={
                "dt_s": dt,
                "freq_error_hz": -freq_err_hz,
                "effective_load_mw": effective_load,
                "imbalance_mw": imbalance_mw,
                "pi_integral_mw": self._freq_integral_mw,
                "cmd_gen_delta_mw": cmd_delta_mw,
                "cmd_bess_mw": bess_mw,
                "rl_bias_mw": rl_bias_mw,
                "forecast_load_mw": pred_load_mw,
            },
            latency_ms=latency_ms,
        )
        if self.audit is not None:
            self.audit.record(decision)
        return decision
