"""Online load forecasting (LMS/trend) & Q-learning RL agent for Power Control AI v2.

Pure Python (stdlib-only) learning layer designed to operate strictly INSIDE
the deterministic SafetyInterlock and ramp/bound guardrails.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any

from .config import GridConfig
from .models import GridState


class OnlineLoadForecaster:
    """Online stochastic-gradient (NLMS) autoregressive load forecaster.

    Predicts load MW ``horizon_steps`` ahead from recent load history and
    first-difference trend, updating weights continuously on every observation.
    """

    def __init__(
        self,
        window_size: int = 4,
        learning_rate: float = 0.08,
    ) -> None:
        self.window_size = max(2, window_size)
        self.learning_rate = learning_rate
        # Predict residual delta: load[t+1] - load[t] from recent deltas + bias
        self.weights: list[float] = [0.0] * (self.window_size - 1)
        self.bias: float = 0.0
        self._history: deque[float] = deque(maxlen=self.window_size + 2)
        self._last_features: list[float] | None = None
        self._last_pred_delta: float = 0.0
        self.updates: int = 0
        self.ema_abs_error: float = 0.0

    def reset_history(self) -> None:
        self._history.clear()
        self._last_features = None
        self._last_pred_delta = 0.0

    def _features(self) -> list[float] | None:
        if len(self._history) < self.window_size:
            return None
        hist = list(self._history)[-self.window_size :]
        # Recent differences normalized by 100 MW
        return [(hist[i + 1] - hist[i]) / 100.0 for i in range(self.window_size - 1)]

    def observe_and_update(self, load_mw: float) -> float:
        """Observe current load, update weights from prior prediction, return next-step forecast."""
        if self._history and self._last_features is not None:
            actual_delta = (load_mw - self._history[-1]) / 100.0
            err = actual_delta - self._last_pred_delta
            self.ema_abs_error = 0.9 * self.ema_abs_error + 0.1 * abs(err * 100.0)
            norm = 1.0 + sum(x * x for x in self._last_features)
            step = self.learning_rate * err / norm
            for i, x in enumerate(self._last_features):
                self.weights[i] = max(-2.0, min(2.0, self.weights[i] + step * x))
            self.bias = max(-1.0, min(1.0, self.bias + step * 0.5))
            self.updates += 1

        self._history.append(load_mw)
        feats = self._features()
        if feats is None:
            self._last_features = None
            self._last_pred_delta = 0.0
            return load_mw

        pred_delta = self.bias + sum(w * x for w, x in zip(self.weights, feats))
        pred_delta = max(-1.5, min(1.5, pred_delta))
        self._last_features = feats
        self._last_pred_delta = pred_delta
        return max(0.0, load_mw + pred_delta * 100.0)

    def forecast(self, horizon_steps: int = 2) -> float:
        if not self._history:
            return 0.0
        cur = self._history[-1]
        if horizon_steps <= 0 or self._last_features is None:
            return cur
        # Damped multi-step extrapolation
        pred_mw = cur
        delta_mw = self._last_pred_delta * 100.0
        for step in range(horizon_steps):
            pred_mw += delta_mw * (0.7 ** step)
        return max(0.0, pred_mw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_size": self.window_size,
            "learning_rate": self.learning_rate,
            "weights": [round(w, 6) for w in self.weights],
            "bias": round(self.bias, 6),
            "updates": self.updates,
            "ema_abs_error": round(self.ema_abs_error, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnlineLoadForecaster:
        obj = cls(
            window_size=int(data.get("window_size", 4)),
            learning_rate=float(data.get("learning_rate", 0.08)),
        )
        obj.weights = [float(w) for w in data.get("weights", obj.weights)]
        obj.bias = float(data.get("bias", 0.0))
        obj.updates = int(data.get("updates", 0))
        obj.ema_abs_error = float(data.get("ema_abs_error", 0.0))
        return obj


@dataclass
class PowerQLearningAgent:
    """Tabular Q-learning agent proposing a bounded proactive generation bias (MW).

    Actions: generation adjustment bias in MW added to the PI/droop output,
    always clamped by the deterministic safety and ramp-rate limits.
    """

    actions_mw: tuple[float, ...] = (-20.0, -10.0, 0.0, 10.0, 20.0)
    alpha: float = 0.15
    gamma: float = 0.90
    epsilon: float = 0.20
    q_table: dict[str, list[float]] = field(default_factory=dict)
    episodes_trained: int = 0
    total_updates: int = 0
    _rng: random.Random = field(default_factory=lambda: random.Random(42), repr=False)

    def discretize(self, state: GridState, config: GridConfig, pred_load_mw: float) -> str:
        freq_err = state.freq_hz - config.nominal_freq_hz
        if freq_err < -0.30:
            f_bin = "f_vlow"
        elif freq_err < -0.06:
            f_bin = "f_low"
        elif freq_err <= 0.06:
            f_bin = "f_ok"
        elif freq_err <= 0.30:
            f_bin = "f_high"
        else:
            f_bin = "f_vhigh"

        imb = pred_load_mw - state.gen_mw
        if imb < -40:
            i_bin = "i_surp"
        elif imb <= 40:
            i_bin = "i_bal"
        else:
            i_bin = "i_def"

        trend = pred_load_mw - state.load_mw
        if trend < -8:
            t_bin = "t_dn"
        elif trend > 8:
            t_bin = "t_up"
        else:
            t_bin = "t_flat"
        return f"{f_bin}|{i_bin}|{t_bin}"

    def _row(self, key: str) -> list[float]:
        if key not in self.q_table:
            self.q_table[key] = [0.0] * len(self.actions_mw)
        return self.q_table[key]

    def select_action(self, key: str, *, explore: bool = False) -> tuple[int, float]:
        row = self._row(key)
        if explore and self._rng.random() < self.epsilon:
            idx = self._rng.randrange(len(self.actions_mw))
            return idx, self.actions_mw[idx]
        best_idx = max(range(len(row)), key=lambda i: row[i])
        return best_idx, self.actions_mw[best_idx]

    def update(self, state_key: str, action_idx: int, reward: float, next_key: str) -> None:
        row = self._row(state_key)
        next_best = max(self._row(next_key))
        target = reward + self.gamma * next_best
        row[action_idx] += self.alpha * (target - row[action_idx])
        self.total_updates += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions_mw": list(self.actions_mw),
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "episodes_trained": self.episodes_trained,
            "total_updates": self.total_updates,
            "q_table": {k: [round(v, 5) for v in vals] for k, vals in self.q_table.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PowerQLearningAgent:
        return cls(
            actions_mw=tuple(float(x) for x in data.get("actions_mw", (-20.0, -10.0, 0.0, 10.0, 20.0))),
            alpha=float(data.get("alpha", 0.15)),
            gamma=float(data.get("gamma", 0.90)),
            epsilon=float(data.get("epsilon", 0.20)),
            q_table={k: [float(v) for v in vals] for k, vals in data.get("q_table", {}).items()},
            episodes_trained=int(data.get("episodes_trained", 0)),
            total_updates=int(data.get("total_updates", 0)),
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PowerQLearningAgent:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def compute_power_reward(freq_hz: float, nominal_freq_hz: float, shed_mw: float, gen_delta_mw: float) -> float:
    """Negative cost rewarding tight frequency regulation and avoiding load shedding."""
    f_err = abs(freq_hz - nominal_freq_hz)
    return -(10.0 * (f_err ** 2) + 2.0 * f_err + 0.08 * shed_mw + 0.002 * abs(gen_delta_mw))


def train_power_agent(
    config: GridConfig | None = None,
    episodes: int = 80,
    steps_per_ep: int = 60,
    scenarios: tuple[str, ...] = ("load_step", "gen_trip", "normal"),
) -> dict[str, Any]:
    """Train both PowerQLearningAgent and OnlineLoadForecaster in closed loop."""
    from .controller import PowerControlAI
    from .models import ActionType, TelemetryStatus
    from .simulator import get_scenario

    cfg = config or GridConfig.default_50hz()
    agent = PowerQLearningAgent(epsilon=0.35)
    forecaster = OnlineLoadForecaster()
    ctrl = PowerControlAI(config=cfg, rl_agent=agent, load_forecaster=forecaster)

    rewards: list[float] = []
    for ep in range(episodes):
        sc_name = scenarios[ep % len(scenarios)]
        fn = get_scenario(sc_name)
        ctrl.reset()
        forecaster.reset_history()
        agent.epsilon = max(0.05, 0.35 * (1.0 - ep / max(1, episodes)))

        freq_hz = cfg.nominal_freq_hz
        voltage_pu = cfg.nominal_voltage_pu
        gen_mw = 800.0
        noncrit_shed = 0.0
        crit_shed = 0.0
        bess_soc = 60.0
        bess_mw = 0.0
        ep_reward = 0.0

        prev_key: str | None = None
        prev_action_idx: int | None = None

        for i in range(steps_per_ep):
            t_s = float(i)
            dist = fn(i, t_s, cfg)
            load_mw = float(dist.get("load_mw", 800.0))
            if "gen_delta_disturbance_mw" in dist:
                gen_mw = max(0.0, gen_mw + float(dist["gen_delta_disturbance_mw"]))

            pred_load = forecaster.observe_and_update(load_mw)
            state = GridState(
                freq_hz=freq_hz,
                voltage_pu=voltage_pu,
                load_mw=load_mw,
                gen_mw=gen_mw,
                noncritical_shed_mw=noncrit_shed,
                critical_shed_mw=crit_shed,
                bess_soc_pct=bess_soc,
                bess_power_mw=bess_mw,
                timestamp_s=t_s,
                telemetry_status=TelemetryStatus.SIMULATED,
            )

            s_key = agent.discretize(state, cfg, pred_load)
            if prev_key is not None and prev_action_idx is not None:
                r = compute_power_reward(freq_hz, cfg.nominal_freq_hz, noncrit_shed + crit_shed, gen_cmd)
                agent.update(prev_key, prev_action_idx, r, s_key)
                ep_reward += r

            decision = ctrl.decide(state, explore=True)
            prev_key = s_key
            prev_action_idx = ctrl.last_rl_action_idx

            gen_cmd = 0.0
            bess_mw = 0.0
            for act in decision.actions:
                if act.action == ActionType.INCREASE_GENERATION and act.mw is not None:
                    gen_cmd += act.mw
                elif act.action == ActionType.DECREASE_GENERATION and act.mw is not None:
                    gen_cmd -= act.mw
                elif act.action == ActionType.DISPATCH_BESS and act.mw is not None:
                    bess_mw += act.mw
                elif act.action == ActionType.CHARGE_BESS and act.mw is not None:
                    bess_mw -= act.mw
                elif act.action == ActionType.SHED_NONCRITICAL_LOAD and act.mw is not None:
                    noncrit_shed += act.mw
                elif act.action == ActionType.RESTORE_LOAD and act.mw is not None:
                    noncrit_shed = max(0.0, noncrit_shed - act.mw)

            gen_mw = max(cfg.min_gen_mw, min(cfg.max_gen_mw, gen_mw + gen_cmd))
            bess_soc = max(0.0, min(100.0, bess_soc - bess_mw / 3600.0))
            eff_load = max(0.0, load_mw - noncrit_shed - crit_shed)
            p_acc_pu = (gen_mw + bess_mw - eff_load) / cfg.rated_capacity_mw
            df_pu = (freq_hz - cfg.nominal_freq_hz) / cfg.nominal_freq_hz
            df_dt = ((p_acc_pu - 2.0 * df_pu) / 10.0) * cfg.nominal_freq_hz
            freq_hz = max(cfg.freq_plausible_min_hz + 0.1, min(cfg.freq_plausible_max_hz - 0.1, freq_hz + df_dt))

        agent.episodes_trained += 1
        rewards.append(ep_reward)

    agent.epsilon = 0.0
    return {
        "agent": agent,
        "forecaster": forecaster,
        "episodes": episodes,
        "early_avg_reward": round(sum(rewards[: max(1, episodes // 5)]) / max(1, episodes // 5), 3),
        "late_avg_reward": round(sum(rewards[-max(1, episodes // 5) :]) / max(1, episodes // 5), 3),
        "q_states": len(agent.q_table),
        "forecaster_ema_abs_err_mw": round(forecaster.ema_abs_error, 3),
    }
