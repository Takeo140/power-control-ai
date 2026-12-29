"""Unit tests for demand/thermal forecaster and Q-learning RL agent in Data Center Control AI v2."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from datacenter_control_ai import (
    ActionType,
    DataCenterConfig,
    DataCenterControlAI,
    DataCenterSimulator,
    DataCenterState,
    OnlineThermalDemandForecaster,
    QLearningCoolingAgent,
    Severity,
    train_datacenter_agent,
)


class TestDataCenterML(unittest.TestCase):
    def test_forecaster_updates(self) -> None:
        fc = OnlineThermalDemandForecaster()
        for i in range(10):
            pred_cpu, pred_temp = fc.observe(50.0 + i * 2.0, 24.0 + i * 0.5)
        self.assertGreater(fc.updates, 0)
        self.assertGreater(pred_cpu, 60.0)
        self.assertGreater(pred_temp, 26.0)

    def test_train_save_load_and_safety_override(self) -> None:
        report = train_datacenter_agent(episodes=25, steps_per_ep=60)
        agent: QLearningCoolingAgent = report["agent"]
        fc: OnlineThermalDemandForecaster = report["forecaster"]
        self.assertGreater(agent.total_updates, 0)
        self.assertGreater(len(agent.q_table), 0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dc_q.json"
            agent.save(p)
            loaded = QLearningCoolingAgent.load(p)
            self.assertEqual(loaded.total_updates, agent.total_updates)

        ai = DataCenterControlAI(DataCenterConfig.hyperscale_dc(), rl_agent=agent, forecaster=fc)
        # Ensure RL cannot override thermal runaway safety cutoff
        d = ai.decide(DataCenterState(max_rack_temp_c=40.0))
        self.assertEqual(d.severity, Severity.CRITICAL)
        self.assertIn(ActionType.ACTIVATE_EMERGENCY_COOLING, {a.action for a in d.actions})

        # Run closed-loop sim with trained RL + forecaster
        sim = DataCenterSimulator(DataCenterConfig.hyperscale_dc())
        res = sim.run(scenario="normal", duration_s=240, controller=ai)
        self.assertEqual(res.breaker_overload_steps, 0)
        self.assertEqual(res.thermal_critical_steps, 0)


if __name__ == "__main__":
    unittest.main()
