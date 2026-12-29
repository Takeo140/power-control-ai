"""Comprehensive test suite for Traffic Signal AI v1.0.0."""

from __future__ import annotations

import json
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
    AuditLogger,
    ControlMode,
    CorridorCoordinator,
    IntersectionConfig,
    IntersectionState,
    Phase,
    Severity,
    SignalStage,
    TelemetryStatus,
    TrafficSignalAI,
    TrafficSimulator,
    compare_fixed_vs_ai,
)
from traffic_signal_ai.cli import main as cli_main


def _make_apps(
    n: float = 2,
    s: float = 2,
    e: float = 2,
    w: float = 2,
    **kwargs,
) -> dict[Approach, ApproachTelemetry]:
    return {
        Approach.NORTH: ApproachTelemetry(queue_veh=n, **kwargs),
        Approach.SOUTH: ApproachTelemetry(queue_veh=s, **kwargs),
        Approach.EAST: ApproachTelemetry(queue_veh=e, **kwargs),
        Approach.WEST: ApproachTelemetry(queue_veh=w, **kwargs),
    }


class TestConfig(unittest.TestCase):
    def test_presets_valid(self) -> None:
        self.assertEqual(IntersectionConfig.standard_4way().validate(), [])
        self.assertEqual(IntersectionConfig.scramble_crossing().validate(), [])

    def test_json_configs_load(self) -> None:
        c1 = IntersectionConfig.from_json_file(ROOT / "configs" / "standard_4way.json")
        c2 = IntersectionConfig.from_json_file(ROOT / "configs" / "scramble_crossing.json")
        self.assertFalse(c1.enable_ped_scramble)
        self.assertTrue(c2.enable_ped_scramble)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            IntersectionConfig.from_dict({"yellow_s": 0.5})


class TestSafetyInterlocks(unittest.TestCase):
    def setUp(self) -> None:
        self.ai = TrafficSignalAI(IntersectionConfig.standard_4way())

    def test_estop_flash(self) -> None:
        d = self.ai.decide(IntersectionState(estop_flash=True, approaches=_make_apps()))
        self.assertEqual(d.mode, ControlMode.FLASH_FAILSAFE)
        self.assertEqual(d.next_stage, SignalStage.FLASH_FAILSAFE)
        self.assertEqual(d.severity, Severity.FAULT)

    def test_mandatory_yellow_to_all_red_clearance(self) -> None:
        # In yellow, not yet elapsed
        d1 = self.ai.decide(
            IntersectionState(
                current_phase=Phase.NS_THROUGH,
                stage=SignalStage.YELLOW,
                stage_elapsed_s=1.0,
                pending_phase=Phase.EW_THROUGH,
                approaches=_make_apps(),
            )
        )
        self.assertEqual(d1.next_stage, SignalStage.YELLOW)

        # Yellow completed -> ALL_RED
        d2 = self.ai.decide(
            IntersectionState(
                current_phase=Phase.NS_THROUGH,
                stage=SignalStage.YELLOW,
                stage_elapsed_s=3.5,
                pending_phase=Phase.EW_THROUGH,
                approaches=_make_apps(),
            )
        )
        self.assertEqual(d2.next_stage, SignalStage.ALL_RED)
        self.assertEqual(d2.pending_phase, Phase.EW_THROUGH)

        # ALL_RED completed -> release GREEN to pending_phase
        d3 = self.ai.decide(
            IntersectionState(
                current_phase=Phase.ALL_RED,
                stage=SignalStage.ALL_RED,
                stage_elapsed_s=2.5,
                pending_phase=Phase.EW_THROUGH,
                approaches=_make_apps(),
            )
        )
        self.assertEqual(d3.next_stage, SignalStage.GREEN)
        self.assertEqual(d3.next_phase, Phase.EW_THROUGH)

    def test_min_green_lock_prevents_early_switch(self) -> None:
        st = IntersectionState(
            current_phase=Phase.NS_THROUGH,
            stage=SignalStage.GREEN,
            stage_elapsed_s=3.0,  # < 10.0s min_green
            approaches=_make_apps(n=0, s=0, e=40, w=40),
        )
        d = self.ai.decide(st)
        self.assertEqual(d.next_stage, SignalStage.GREEN)
        self.assertEqual(d.next_phase, Phase.NS_THROUGH)
        self.assertIn("min_green_lock", d.interlocks_triggered)

    def test_sensor_fault_falls_back_to_fixed_time(self) -> None:
        st = IntersectionState(
            current_phase=Phase.NS_THROUGH,
            stage=SignalStage.GREEN,
            stage_elapsed_s=15.0,
            telemetry_status=TelemetryStatus.BAD_QUALITY,
            approaches=_make_apps(),
        )
        d = self.ai.decide(st)
        self.assertEqual(d.mode, ControlMode.FIXED_TIME)
        self.assertEqual(d.severity, Severity.FAULT)

    def test_stale_telemetry_fallback(self) -> None:
        st = IntersectionState(telemetry_age_s=12.0, approaches=_make_apps())
        d = self.ai.decide(st)
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertIn("sensor_fault_fallback", d.interlocks_triggered)

    def test_nan_telemetry_fallback(self) -> None:
        apps = _make_apps()
        apps[Approach.NORTH] = ApproachTelemetry(queue_veh=float("nan"))
        d = self.ai.decide(IntersectionState(approaches=apps))
        self.assertEqual(d.severity, Severity.FAULT)


class TestAdaptiveController(unittest.TestCase):
    def setUp(self) -> None:
        self.ai = TrafficSignalAI(IntersectionConfig.standard_4way())

    def test_max_pressure_switches_via_yellow(self) -> None:
        st = IntersectionState(
            current_phase=Phase.NS_THROUGH,
            stage=SignalStage.GREEN,
            stage_elapsed_s=20.0,
            approaches=_make_apps(n=1, s=1, e=30, w=30),
        )
        d = self.ai.decide(st)
        self.assertEqual(d.next_stage, SignalStage.YELLOW)
        self.assertEqual(d.pending_phase, Phase.EW_THROUGH)

    def test_emergency_preemption(self) -> None:
        apps = _make_apps(n=25, s=25, e=1, w=1)
        apps[Approach.EAST] = ApproachTelemetry(queue_veh=1, emergency_vehicle=True, emergency_eta_s=12.0)
        st = IntersectionState(
            current_phase=Phase.NS_THROUGH,
            stage=SignalStage.GREEN,
            stage_elapsed_s=12.0,
            approaches=apps,
        )
        d = self.ai.decide(st)
        self.assertEqual(d.mode, ControlMode.EMERGENCY_PREEMPTION)
        self.assertEqual(d.next_stage, SignalStage.YELLOW)
        self.assertEqual(d.pending_phase, Phase.EW_THROUGH)

    def test_anti_starvation_forces_switch(self) -> None:
        # Simulate EW never served for 100s
        st = IntersectionState(
            timestamp_s=100.0,
            current_phase=Phase.NS_THROUGH,
            stage=SignalStage.GREEN,
            stage_elapsed_s=15.0,
            approaches=_make_apps(n=20, s=20, e=1, w=1),
        )
        d = self.ai.decide(st)
        self.assertIn("anti_starvation_forced_switch", d.interlocks_triggered)
        self.assertEqual(d.next_stage, SignalStage.YELLOW)
        self.assertEqual(d.pending_phase, Phase.EW_THROUGH)

    def test_scramble_crossing_triggered(self) -> None:
        ai = TrafficSignalAI(IntersectionConfig.scramble_crossing())
        apps = _make_apps(n=2, s=2, e=2, w=2, ped_waiting=10, ped_max_wait_s=50.0)
        st = IntersectionState(
            timestamp_s=40.0,
            current_phase=Phase.NS_THROUGH,
            stage=SignalStage.GREEN,
            stage_elapsed_s=20.0,
            approaches=apps,
        )
        d = ai.decide(st)
        self.assertEqual(d.next_stage, SignalStage.YELLOW)
        self.assertEqual(d.pending_phase, Phase.PED_SCRAMBLE)

    def test_corridor_coordinator_bias(self) -> None:
        coord = CorridorCoordinator(["I1", "I2", "I3"], spacing_m=400.0, progression_speed_kmh=45.0)
        b1 = coord.compute_bias("I1", 0.0)
        self.assertIn(Phase.EW_THROUGH, b1)

    def test_audit_logger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "audit.jsonl"
            logger = AuditLogger(p)
            ai = TrafficSignalAI(audit_logger=logger)
            ai.decide(IntersectionState(approaches=_make_apps()))
            self.assertEqual(len(logger), 1)
            self.assertIn("decision_id", json.loads(p.read_text(encoding="utf-8").strip()))


class TestSimulatorAndCLI(unittest.TestCase):
    def test_ai_beats_fixed_time_on_morning_rush(self) -> None:
        report = compare_fixed_vs_ai(scenario="morning_rush", duration_s=300)
        self.assertEqual(report["adaptive_ai"]["safety_violations"], 0)
        self.assertLess(
            report["adaptive_ai"]["avg_delay_s_per_veh"],
            report["fixed_time"]["avg_delay_s_per_veh"],
        )

    def test_emergency_scenario_clears_fast(self) -> None:
        sim = TrafficSimulator()
        res = sim.run(scenario="emergency_vehicle", duration_s=180)
        self.assertEqual(res.safety_violations, 0)
        self.assertIsNotNone(res.evp_clearance_s)
        self.assertLessEqual(res.evp_clearance_s, 15.0)

    def test_zero_safety_violations_on_all_scenarios(self) -> None:
        sim = TrafficSimulator()
        for sc in ("normal", "morning_rush", "evening_rush", "event_surge", "emergency_vehicle", "sensor_fault", "accident_blockage"):
            res = sim.run(scenario=sc, duration_s=180)
            self.assertEqual(res.safety_violations, 0, msg=f"Safety violation in {sc}")

    def test_cli_compare_and_validate(self) -> None:
        self.assertEqual(cli_main(["validate-config", str(ROOT / "configs" / "standard_4way.json")]), 0)
        self.assertEqual(cli_main(["compare", "--scenario", "morning_rush", "--duration", "120"]), 0)


if __name__ == "__main__":
    unittest.main()
