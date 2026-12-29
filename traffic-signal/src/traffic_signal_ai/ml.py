"""Online arrival-rate forecasting & Q-learning RL agent for Traffic Signal AI v2.

Pure Python (stdlib-only) learning layer designed to operate strictly INSIDE
the deterministic SafetyInterlock (guaranteed 0 conflict violations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any

from .config import IntersectionConfig
from .models import (
    Approach,
    ApproachTelemetry,
    IntersectionState,
    PHASE_APPROACHES,
    Phase,
    SignalStage,
    TelemetryStatus,
)


class TrafficFlowForecaster:
    """Online exponential-smoothing + trend forecaster per approach (N/S/E/W)."""

    def __init__(self, alpha: float = 0.30, beta: float = 0.10) -> None:
        self.alpha = alpha
        self.beta = beta
        self.level: dict[str, float] = {a.value: 0.25 for a in Approach}
        self.trend: dict[str, float] = {a.value: 0.0 for a in Approach}
        self.updates: int = 0
        self.ema_abs_error: float = 0.0

    def observe(self, approach: Approach, rate_vps: float) -> float:
        key = approach.value
        prev_level = self.level[key]
        prev_trend = self.trend[key]
        pred = max(0.0, prev_level + prev_trend)
        err = abs(rate_vps - pred)
        self.ema_abs_error = 0.9 * self.ema_abs_error + 0.1 * err
        new_level = self.alpha * rate_vps + (1.0 - self.alpha) * (prev_level + prev_trend)
        new_trend = self.beta * (new_level - prev_level) + (1.0 - self.beta) * prev_trend
        self.level[key] = new_level
        self.trend[key] = new_trend
        self.updates += 1
        return max(0.0, new_level + new_trend * 5.0)

    def predict(self, approach: Approach, horizon_s: float = 10.0) -> float:
        key = approach.value
        return max(0.0, self.level[key] + self.trend[key] * min(horizon_s, 15.0) * 0.5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "level": {k: round(v, 5) for k, v in self.level.items()},
            "trend": {k: round(v, 5) for k, v in self.trend.items()},
            "updates": self.updates,
            "ema_abs_error": round(self.ema_abs_error, 5),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrafficFlowForecaster:
        obj = cls(alpha=float(data.get("alpha", 0.30)), beta=float(data.get("beta", 0.10)))
        obj.level = {k: float(v) for k, v in data.get("level", obj.level).items()}
        obj.trend = {k: float(v) for k, v in data.get("trend", obj.trend).items()}
        obj.updates = int(data.get("updates", 0))
        obj.ema_abs_error = float(data.get("ema_abs_error", 0.0))
        return obj


@dataclass
class QLearningSignalAgent:
    """Tabular Q-learning agent learning a phase hold vs. switch policy.

    Action 0: hold current green phase
    Action 1: request switch to opposing through phase (filtered by SafetyInterlock!)
    """

    alpha: float = 0.18
    gamma: float = 0.90
    epsilon: float = 0.25
    q_table: dict[str, list[float]] = field(default_factory=dict)
    episodes_trained: int = 0
    total_updates: int = 0
    _rng: random.Random = field(default_factory=lambda: random.Random(42), repr=False)

    def discretize(
        self,
        state: IntersectionState,
        forecaster: TrafficFlowForecaster | None = None,
    ) -> str:
        ns_q = sum(state.approaches[a].queue_veh for a in (Approach.NORTH, Approach.SOUTH) if a in state.approaches)
        ew_q = sum(state.approaches[a].queue_veh for a in (Approach.EAST, Approach.WEST) if a in state.approaches)
        if forecaster is not None:
            ns_q += 8.0 * (forecaster.predict(Approach.NORTH) + forecaster.predict(Approach.SOUTH))
            ew_q += 8.0 * (forecaster.predict(Approach.EAST) + forecaster.predict(Approach.WEST))

        diff = ns_q - ew_q
        if diff > 10:
            imbal = "ns_heavy"
        elif diff > 3:
            imbal = "ns_mild"
        elif diff < -10:
            imbal = "ew_heavy"
        elif diff < -3:
            imbal = "ew_mild"
        else:
            imbal = "bal"

        p = "NS" if state.current_phase == Phase.NS_THROUGH else "EW"
        if state.stage_elapsed_s < 10:
            t_bin = "t0"
        elif state.stage_elapsed_s < 25:
            t_bin = "t1"
        elif state.stage_elapsed_s < 45:
            t_bin = "t2"
        else:
            t_bin = "t3"
        return f"{p}|{imbal}|{t_bin}"

    def _row(self, key: str) -> list[float]:
        if key not in self.q_table:
            self.q_table[key] = [0.0, 0.0]
        return self.q_table[key]

    def select_action(self, key: str, *, explore: bool = False) -> int:
        row = self._row(key)
        if explore and self._rng.random() < self.epsilon:
            return self._rng.randrange(2)
        return 0 if row[0] >= row[1] else 1

    def update(self, state_key: str, action: int, reward: float, next_key: str) -> None:
        row = self._row(state_key)
        next_best = max(self._row(next_key))
        row[action] += self.alpha * (reward + self.gamma * next_best - row[action])
        self.total_updates += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "episodes_trained": self.episodes_trained,
            "total_updates": self.total_updates,
            "q_table": {k: [round(v, 5) for v in vals] for k, vals in self.q_table.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QLearningSignalAgent:
        return cls(
            alpha=float(data.get("alpha", 0.18)),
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
    def load(cls, path: str | Path) -> QLearningSignalAgent:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def train_signal_agent(
    config: IntersectionConfig | None = None,
    episodes: int = 80,
    duration_s: int = 200,
    scenarios: tuple[str, ...] = ("morning_rush", "evening_rush", "normal"),
) -> dict[str, Any]:
    """Train QLearningSignalAgent & TrafficFlowForecaster inside the safe simulator."""
    from .controller import TrafficSignalAI
    from .simulator import get_scenario

    cfg = config or IntersectionConfig.standard_4way()
    agent = QLearningSignalAgent(epsilon=0.35)
    forecaster = TrafficFlowForecaster()
    ctrl = TrafficSignalAI(config=cfg, rl_agent=agent, flow_forecaster=forecaster)

    rewards: list[float] = []
    for ep in range(episodes):
        fn = get_scenario(scenarios[ep % len(scenarios)])
        ctrl.reset()
        agent.epsilon = max(0.05, 0.35 * (1.0 - ep / max(1, episodes)))

        queues = {a: 2.0 for a in Approach}
        peds = {a: 1.0 for a in Approach}
        cur_phase = Phase.NS_THROUGH
        cur_stage = SignalStage.GREEN
        stage_elapsed = 0.0
        pending_phase: Phase | None = None

        prev_key: str | None = None
        prev_action: int | None = None
        ep_reward = 0.0

        for t_s in range(duration_s):
            sc = fn(float(t_s))
            arr = sc["arr"]
            approaches = {}
            for a in Approach:
                forecaster.observe(a, arr[a])
                approaches[a] = ApproachTelemetry(
                    queue_veh=queues[a],
                    arrival_rate_vps=arr[a],
                    occupancy=min(1.0, queues[a] / 60.0),
                    ped_waiting=int(peds[a]),
                    downstream_occupancy=min(0.95, 0.2 + 0.45 * (queues[a] / 60.0)),
                )
            st = IntersectionState(
                intersection_id="TRAIN-INT",
                timestamp_s=float(t_s),
                current_phase=cur_phase,
                stage=cur_stage,
                stage_elapsed_s=stage_elapsed,
                pending_phase=pending_phase,
                approaches=approaches,
                telemetry_status=TelemetryStatus.SIMULATED,
            )

            s_key = agent.discretize(st, forecaster)
            dec = ctrl.decide(st, explore=True)
            chosen_act = ctrl.last_rl_action

            # Advance queues
            served = 0.0
            served_apps = PHASE_APPROACHES.get(dec.next_phase, ()) if dec.next_stage == SignalStage.GREEN else ()
            for a in Approach:
                queues[a] += arr[a]
                if a in served_apps:
                    d = min(queues[a], 0.85)
                    queues[a] -= d
                    served += d
                queues[a] = min(60.0, queues[a])

            tot_q = sum(queues.values())
            switched = 1.0 if dec.next_stage == SignalStage.YELLOW else 0.0
            r = served * 2.5 - tot_q * 0.15 - switched * 0.8
            if prev_key is not None and prev_action is not None:
                agent.update(prev_key, prev_action, r, s_key)
                ep_reward += r
            if cur_stage == SignalStage.GREEN:
                prev_key, prev_action = s_key, chosen_act

            if dec.next_phase != cur_phase or dec.next_stage != cur_stage:
                cur_phase, cur_stage, pending_phase = dec.next_phase, dec.next_stage, dec.pending_phase
                stage_elapsed = 0.0
            else:
                stage_elapsed += 1.0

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
        "forecaster_ema_abs_err_vps": round(forecaster.ema_abs_error, 4),
    }
