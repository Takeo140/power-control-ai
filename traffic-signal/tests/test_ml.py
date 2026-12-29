"""Unit tests for arrival forecaster and Q-learning RL agent in Traffic Signal AI v2."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from traffic_signal_ai import (
    Approach,
    ApproachTelemetry,
    IntersectionConfig,
    IntersectionState,
    QLearningSignalAgent,
    Severity,
    SignalStage,
    TrafficFlowForecaster,
    TrafficSignalAI,
    TrafficSimulator,
    train_signal_agent,
)


class TestTrafficML(unittest.TestCase):
    def test_flow_forecaster_updates(self) -> None:
        fc = TrafficFlowForecaster()
        for _ in range(10):
            pred = fc.observe(Approach.EAST, 0.65)
        self.assertGreater(fc.updates, 0)
        self.assertGreater(pred, 0.45)

    def test_train_save_load_and_zero_safety_violations(self) -> None:
        report = train_signal_agent(episodes=25, duration_s=120)
        agent: QLearningSignalAgent = report["agent"]
        fc: TrafficFlowForecaster = report["forecaster"]
        self.assertGreater(agent.total_updates, 0)
        self.assertGreater(len(agent.q_table), 0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "signal_q.json"
            agent.save(p)
            loaded = QLearningSignalAgent.load(p)
            self.assertEqual(loaded.total_updates, agent.total_updates)

        ai = TrafficSignalAI(IntersectionConfig.standard_4way(), rl_agent=agent, flow_forecaster=fc)
        sim = TrafficSimulator(IntersectionConfig.standard_4way())
        res = sim.run(scenario="morning_rush", duration_s=240, controller=ai)
        self.assertEqual(res.safety_violations, 0)

        # Ensure RL cannot override E-stop flash
        st = IntersectionState(
            estop_flash=True,
            approaches={a: ApproachTelemetry() for a in Approach},
        )
        d = ai.decide(st)
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertEqual(d.next_stage, SignalStage.FLASH_FAILSAFE)


if __name__ == "__main__":
    unittest.main()
