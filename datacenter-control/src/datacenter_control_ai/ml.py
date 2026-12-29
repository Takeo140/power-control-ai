"""Online demand/thermal forecasting & Q-learning RL agent for Data Center Control AI v2.

Pure Python (stdlib-only) learning layer designed to operate strictly INSIDE
the deterministic SafetyInterlock (thermal runaway, UPS drain, PDU breaker limits).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any

from .config import DataCenterConfig
from .models import ActionType, DataCenterState, TelemetryStatus


class OnlineThermalDemandForecaster:
    """Online exponential-smoothing + trend forecaster for CPU load & ambient temperature."""

    def __init__(self, alpha: float = 0.30, beta: float = 0.10) -> None:
        self.alpha = alpha
        self.beta = beta
        self.cpu_level = 55.0
        self.cpu_trend = 0.0
        self.temp_level = 22.0
        self.temp_trend = 0.0
        self.updates = 0
        self.ema_cpu_err = 0.0

    def observe(self, cpu_util_pct: float, max_rack_temp_c: float) -> tuple[float, float]:
        pred_cpu = max(0.0, min(100.0, self.cpu_level + self.cpu_trend))
        self.ema_cpu_err = 0.9 * self.ema_cpu_err + 0.1 * abs(cpu_util_pct - pred_cpu)

        new_cpu = self.alpha * cpu_util_pct + (1.0 - self.alpha) * (self.cpu_level + self.cpu_trend)
        self.cpu_trend = self.beta * (new_cpu - self.cpu_level) + (1.0 - self.beta) * self.cpu_trend
        self.cpu_level = new_cpu

        new_t = self.alpha * max_rack_temp_c + (1.0 - self.alpha) * (self.temp_level + self.temp_trend)
        self.temp_trend = self.beta * (new_t - self.temp_level) + (1.0 - self.beta) * self.temp_trend
        self.temp_level = new_t

        self.updates += 1
        return self.predict_horizon(steps=3)

    def predict_horizon(self, steps: int = 3) -> tuple[float, float]:
        pred_cpu = max(0.0, min(100.0, self.cpu_level + self.cpu_trend * steps))
        pred_temp = self.temp_level + self.temp_trend * steps
        return pred_cpu, pred_temp

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_level": round(self.cpu_level, 3),
            "cpu_trend": round(self.cpu_trend, 3),
            "temp_level": round(self.temp_level, 3),
            "temp_trend": round(self.temp_trend, 3),
            "updates": self.updates,
            "ema_cpu_err": round(self.ema_cpu_err, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnlineThermalDemandForecaster:
        obj = cls()
        obj.cpu_level = float(data.get("cpu_level", 55.0))
        obj.cpu_trend = float(data.get("cpu_trend", 0.0))
        obj.temp_level = float(data.get("temp_level", 22.0))
        obj.temp_trend = float(data.get("temp_trend", 0.0))
        obj.updates = int(data.get("updates", 0))
        obj.ema_cpu_err = float(data.get("ema_cpu_err", 0.0))
        return obj


@dataclass
class QLearningCoolingAgent:
    """Tabular Q-learning agent optimizing CRAC setpoint delta (°C) & proactive scale bias.

    Actions are (crac_delta_c, fan_offset_pct) tuples bounded by SafetyInterlock.
    """

    actions: tuple[tuple[float, float], ...] = (
        (-1.0, 10.0),
        (-0.5, 5.0),
        (0.0, 0.0),
        (0.5, -5.0),
        (1.0, -10.0),
    )
    alpha: float = 0.16
    gamma: float = 0.90
    epsilon: float = 0.25
    q_table: dict[str, list[float]] = field(default_factory=dict)
    episodes_trained: int = 0
    total_updates: int = 0
    _rng: random.Random = field(default_factory=lambda: random.Random(42), repr=False)

    def discretize(self, state: DataCenterState, pred_cpu: float, pred_temp: float) -> str:
        if pred_temp >= 34.0:
            t_bin = "t_hot"
        elif pred_temp >= 29.0:
            t_bin = "t_warm"
        elif pred_temp >= 24.0:
            t_bin = "t_ok"
        else:
            t_bin = "t_cool"

        if pred_cpu >= 78.0:
            c_bin = "c_high"
        elif pred_cpu >= 50.0:
            c_bin = "c_mid"
        else:
            c_bin = "c_low"

        a_bin = "a_cool" if state.ambient_temp_c <= 16.5 else "a_warm"
        return f"{t_bin}|{c_bin}|{a_bin}"

    def _row(self, key: str) -> list[float]:
        if key not in self.q_table:
            self.q_table[key] = [0.0] * len(self.actions)
        return self.q_table[key]

    def select_action(self, key: str, *, explore: bool = False) -> tuple[int, tuple[float, float]]:
        row = self._row(key)
        if explore and self._rng.random() < self.epsilon:
            idx = self._rng.randrange(len(self.actions))
            return idx, self.actions[idx]
        best_idx = max(range(len(row)), key=lambda i: row[i])
        return best_idx, self.actions[best_idx]

    def update(self, state_key: str, action_idx: int, reward: float, next_key: str) -> None:
        row = self._row(state_key)
        next_best = max(self._row(next_key))
        row[action_idx] += self.alpha * (reward + self.gamma * next_best - row[action_idx])
        self.total_updates += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": [list(a) for a in self.actions],
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "episodes_trained": self.episodes_trained,
            "total_updates": self.total_updates,
            "q_table": {k: [round(v, 5) for v in vals] for k, vals in self.q_table.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QLearningCoolingAgent:
        return cls(
            actions=tuple((float(a[0]), float(a[1])) for a in data.get("actions", cls.actions)),
            alpha=float(data.get("alpha", 0.16)),
            gamma=float(data.get("gamma", 0.90)),
            epsilon=float(data.get("epsilon", 0.25)),
            q_table={k: [float(v) for v in vals] for k, vals in data.get("q_table", {}).items()},
            episodes_trained=int(data.get("episodes_trained", 0)),
            total_updates=int(data.get("total_updates", 0)),
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> QLearningCoolingAgent:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def train_datacenter_agent(
    config: DataCenterConfig | None = None,
    episodes: int = 80,
    steps_per_ep: int = 80,
    scenarios: tuple[str, ...] = ("normal", "traffic_spike", "heatwave"),
) -> dict[str, Any]:
    """Train QLearningCoolingAgent & OnlineThermalDemandForecaster in closed loop."""
    from .controller import DataCenterControlAI
    from .simulator import get_scenario

    cfg = config or DataCenterConfig.hyperscale_dc()
    agent = QLearningCoolingAgent(epsilon=0.35)
    forecaster = OnlineThermalDemandForecaster()
    ctrl = DataCenterControlAI(config=cfg, rl_agent=agent, forecaster=forecaster)

    rewards: list[float] = []
    for ep in range(episodes):
        fn = get_scenario(scenarios[ep % len(scenarios)])
        ctrl.reset()
        agent.epsilon = max(0.05, 0.35 * (1.0 - ep / max(1, episodes)))

        active_nodes = 72
        crac_sp = 21.0
        fan_pct = 55.0
        free_cooling = False
        inlet_temp = 21.5
        max_rack_temp = 26.0
        ep_reward = 0.0
        prev_key: str | None = None
        prev_idx: int | None = None

        for i in range(steps_per_ep):
            t_s = i * 2.0
            sc = fn(t_s)
            demand = float(sc["demand"])
            ambient_c = float(sc["ambient_c"])
            cpu_util = max(5.0, min(99.0, (demand / max(1, active_nodes)) * 100.0))
            p99_lat = 25.0 + 0.014 * (cpu_util ** 2)
            it_kw = active_nodes * (1.8 + 2.6 * (cpu_util / 100.0))
            fan_kw = 55.0 * ((fan_pct / 100.0) ** 3)
            ambient_lift = max(1.0, ambient_c - crac_sp + 6.0)
            chiller_factor = 0.06 if free_cooling else (0.18 + 0.012 * ambient_lift)
            cool_kw = fan_kw + it_kw * chiller_factor

            pred_cpu, pred_temp = forecaster.observe(cpu_util, max_rack_temp)
            st = DataCenterState(
                dc_id="TRAIN-DC",
                timestamp_s=t_s,
                active_nodes=active_nodes,
                total_nodes=120,
                cpu_util_pct=cpu_util,
                p99_latency_ms=p99_lat,
                it_power_kw=it_kw,
                cooling_power_kw=cool_kw,
                pdu_capacity_kw=650.0,
                inlet_temp_c=inlet_temp,
                max_rack_temp_c=max_rack_temp,
                ambient_temp_c=ambient_c,
                crac_setpoint_c=crac_sp,
                fan_speed_pct=fan_pct,
                free_cooling_active=free_cooling,
                telemetry_status=TelemetryStatus.SIMULATED,
            )

            s_key = agent.discretize(st, pred_cpu, pred_temp)
            pue = (it_kw + cool_kw) / max(1.0, it_kw)
            thermal_pen = max(0.0, max_rack_temp - cfg.rack_temp_warning_c) * 2.5
            sla_pen = max(0.0, p99_lat - cfg.sla_latency_target_ms) * 0.05
            r = -(pue * 4.0 + thermal_pen + sla_pen)

            if prev_key is not None and prev_idx is not None:
                agent.update(prev_key, prev_idx, r, s_key)
                ep_reward += r

            dec = ctrl.decide(st, explore=True)
            prev_key = s_key
            prev_idx = ctrl.last_rl_action_idx

            for act in dec.actions:
                if act.action == ActionType.SCALE_UP_NODES and act.value is not None:
                    active_nodes = min(120, active_nodes + int(act.value))
                elif act.action == ActionType.SCALE_DOWN_NODES and act.value is not None:
                    active_nodes = max(cfg.min_active_nodes, active_nodes - int(act.value))
                elif act.action == ActionType.SET_CRAC_SETPOINT and act.value is not None:
                    crac_sp = float(act.value)
                elif act.action == ActionType.SET_FAN_SPEED and act.value is not None:
                    fan_pct = float(act.value)
                elif act.action == ActionType.ENABLE_FREE_COOLING:
                    free_cooling = True
                elif act.action == ActionType.DISABLE_FREE_COOLING:
                    free_cooling = False

            cooling_effect = (100.0 - fan_pct) * 0.04
            target_inlet = crac_sp + (0.008 * it_kw) + (0.12 * max(0.0, ambient_c - 22.0)) - (1.2 if free_cooling else 0.0)
            inlet_temp += 0.25 * (target_inlet - inlet_temp)
            max_rack_temp += 0.30 * ((inlet_temp + 3.0 + 0.06 * cpu_util + cooling_effect) - max_rack_temp)

        agent.episodes_trained += 1
        rewards.append(ep_reward)

    agent.epsilon = 0.0
    return {
        "agent": agent,
        "forecaster": forecaster,
        "episodes": episodes,
        "early_avg_reward": round(sum(rewards[: max(1, episodes // 5)]) / max(1, episodes // 5), 2),
        "late_avg_reward": round(sum(rewards[-max(1, episodes // 5) :]) / max(1, episodes // 5), 2),
        "q_states": len(agent.q_table),
        "forecaster_ema_cpu_err_pct": round(forecaster.ema_cpu_err, 3),
    }
