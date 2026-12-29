"""Unit tests for online load forecaster and Q-learning RL agent in Power Control AI v2."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from power_control_ai import (
    ActionType,
    GridConfig,
    GridSimulator,
    GridState,
    OnlineLoadForecaster,
    PowerControlAI,
    PowerQLearningAgent,
    Severity,
    train_power_agent,
)


class TestPowerML(unittest.TestCase):
    def test_online_forecaster_updates(self) -> None:
        fc = OnlineLoadForecaster(window_size=4, learning_rate=0.1)
        for v in [800, 810, 820, 830, 840, 850]:
            pred = fc.observe_and_update(float(v))
        self.assertGreater(fc.updates, 0)
        self.assertGreater(pred, 840.0)

    def test_train_save_load_and_safe_operation(self) -> None:
        report = train_power_agent(episodes=30, steps_per_ep=40)
        agent: PowerQLearningAgent = report["agent"]
        fc: OnlineLoadForecaster = report["forecaster"]
        self.assertGreater(agent.total_updates, 0)
        self.assertGreater(len(agent.q_table), 0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "power_q.json"
            agent.save(p)
            loaded = PowerQLearningAgent.load(p)
            self.assertEqual(loaded.total_updates, agent.total_updates)

        # Ensure RL never bypasses E-stop safety interlock
        ai = PowerControlAI(GridConfig.default_50hz(), rl_agent=agent, load_forecaster=fc)
        d = ai.decide(GridState(freq_hz=49.0, estop_active=True))
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertEqual(d.actions[0].action, ActionType.SAFE_HOLD)

        # Run closed-loop sim with trained RL + forecaster
        sim = GridSimulator(GridConfig.default_50hz())
        res = sim.run(scenario="load_step", steps=60, controller=ai)
        self.assertEqual(res.fault_steps, 0)


if __name__ == "__main__":
    unittest.main()
