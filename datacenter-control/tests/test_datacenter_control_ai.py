"""Comprehensive test suite for Data Center Control AI v1.0.0."""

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

from datacenter_control_ai import (
    ActionType,
    AuditLogger,
    DataCenterConfig,
    DataCenterControlAI,
    DataCenterSimulator,
    DataCenterState,
    Severity,
    TelemetryStatus,
    compare_static_vs_ai,
)
from datacenter_control_ai.cli import main as cli_main


class TestConfig(unittest.TestCase):
    def test_presets_valid(self) -> None:
        self.assertEqual(DataCenterConfig.hyperscale_dc().validate(), [])
        self.assertEqual(DataCenterConfig.edge_room().validate(), [])

    def test_json_configs_load(self) -> None:
        c1 = DataCenterConfig.from_json_file(ROOT / "configs" / "hyperscale_dc.json")
        c2 = DataCenterConfig.from_json_file(ROOT / "configs" / "edge_room.json")
        self.assertEqual(c1.name, "hyperscale-dc")
        self.assertEqual(c2.name, "edge-room")

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DataCenterConfig.from_dict({"cpu_scale_down_pct": 80.0, "cpu_scale_up_pct": 50.0})


class TestSafetyInterlocks(unittest.TestCase):
    def setUp(self) -> None:
        self.ai = DataCenterControlAI(DataCenterConfig.hyperscale_dc())

    def test_estop_forces_max_cooling(self) -> None:
        d = self.ai.decide(DataCenterState(estop_active=True))
        types = {a.action for a in d.actions}
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertIn(ActionType.SAFE_HOLD, types)
        self.assertIn(ActionType.ACTIVATE_EMERGENCY_COOLING, types)

    def test_sensor_fault_triggers_conservative_cooling(self) -> None:
        d = self.ai.decide(DataCenterState(telemetry_status=TelemetryStatus.BAD_QUALITY))
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertIn(ActionType.SET_FAN_SPEED, {a.action for a in d.actions})

    def test_stale_and_nan_telemetry(self) -> None:
        self.assertEqual(self.ai.decide(DataCenterState(telemetry_age_s=15.0)).severity, Severity.FAULT)
        self.assertEqual(self.ai.decide(DataCenterState(inlet_temp_c=float("nan"))).severity, Severity.FAULT)

    def test_ups_critical_drain(self) -> None:
        d = self.ai.decide(DataCenterState(grid_available=False, ups_soc_pct=15.0))
        types = {a.action for a in d.actions}
        self.assertEqual(d.severity, Severity.CRITICAL)
        self.assertIn(ActionType.GRACEFUL_DRAIN_UPS, types)
        self.assertIn(ActionType.SHED_NONCRITICAL_WORKLOAD, types)

    def test_thermal_critical_cutoff(self) -> None:
        d = self.ai.decide(DataCenterState(max_rack_temp_c=40.0))
        types = {a.action for a in d.actions}
        self.assertEqual(d.severity, Severity.CRITICAL)
        self.assertIn(ActionType.ACTIVATE_EMERGENCY_COOLING, types)
        self.assertIn(ActionType.SHED_NONCRITICAL_WORKLOAD, types)


class TestController(unittest.TestCase):
    def setUp(self) -> None:
        self.ai = DataCenterControlAI(DataCenterConfig.hyperscale_dc())

    def test_scale_up_and_cooldown(self) -> None:
        d1 = self.ai.decide(DataCenterState(timestamp_s=0.0, cpu_util_pct=88.0, active_nodes=60, total_nodes=120))
        self.assertIn(ActionType.SCALE_UP_NODES, {a.action for a in d1.actions})
        # Within cooldown
        d2 = self.ai.decide(DataCenterState(timestamp_s=4.0, cpu_util_pct=88.0, active_nodes=64, total_nodes=120))
        self.assertNotIn(ActionType.SCALE_UP_NODES, {a.action for a in d2.actions})

    def test_scale_down_on_low_util(self) -> None:
        d = self.ai.decide(
            DataCenterState(timestamp_s=20.0, cpu_util_pct=20.0, p99_latency_ms=30.0, active_nodes=80, batch_queue_pct=10.0)
        )
        self.assertIn(ActionType.SCALE_DOWN_NODES, {a.action for a in d.actions})

    def test_pdu_power_cap_peak_shave_and_critical_shed(self) -> None:
        d_cap = self.ai.decide(DataCenterState(it_power_kw=480.0, cooling_power_kw=130.0, pdu_capacity_kw=650.0, bess_soc_pct=60.0))
        types = {a.action for a in d_cap.actions}
        self.assertIn(ActionType.DISCHARGE_BESS_PEAK_SHAVE, types)
        self.assertIn(ActionType.THROTTLE_BATCH_JOBS, types)

        d_crit = self.ai.decide(DataCenterState(it_power_kw=520.0, cooling_power_kw=120.0, pdu_capacity_kw=650.0))
        self.assertEqual(d_crit.severity, Severity.CRITICAL)
        self.assertIn(ActionType.SET_POWER_CAP, {a.action for a in d_crit.actions})

    def test_free_cooling_hysteresis(self) -> None:
        d_on = self.ai.decide(DataCenterState(ambient_temp_c=12.0, free_cooling_active=False))
        self.assertIn(ActionType.ENABLE_FREE_COOLING, {a.action for a in d_on.actions})
        # Inside hysteresis band (16.5 .. 18.0) -> do not disable
        d_hold = self.ai.decide(DataCenterState(ambient_temp_c=17.2, free_cooling_active=True))
        self.assertNotIn(ActionType.DISABLE_FREE_COOLING, {a.action for a in d_hold.actions})
        # Above hysteresis band -> disable
        d_off = self.ai.decide(DataCenterState(ambient_temp_c=19.0, free_cooling_active=True))
        self.assertIn(ActionType.DISABLE_FREE_COOLING, {a.action for a in d_off.actions})

    def test_audit_logger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "audit.jsonl"
            logger = AuditLogger(p)
            ai = DataCenterControlAI(audit_logger=logger)
            ai.decide(DataCenterState())
            self.assertEqual(len(logger), 1)
            self.assertIn("decision_id", json.loads(p.read_text(encoding="utf-8").strip()))


class TestSimulatorAndCLI(unittest.TestCase):
    def test_ai_improves_pue_and_energy_on_normal(self) -> None:
        report = compare_static_vs_ai(scenario="normal", duration_s=240)
        self.assertLess(report["adaptive_ai"]["avg_pue"], report["static_baseline"]["avg_pue"])
        self.assertLess(report["adaptive_ai"]["total_energy_kwh"], report["static_baseline"]["total_energy_kwh"])
        self.assertEqual(report["adaptive_ai"]["breaker_overload_steps"], 0)

    def test_sensor_fault_and_outage_scenarios(self) -> None:
        sim = DataCenterSimulator()
        sf = sim.run(scenario="sensor_fault", duration_s=120)
        self.assertGreater(sf.fault_steps, 0)
        po = sim.run(scenario="power_outage", duration_s=180)
        self.assertEqual(po.breaker_overload_steps, 0)

    def test_cli_validate_and_compare(self) -> None:
        self.assertEqual(cli_main(["validate-config", str(ROOT / "configs" / "hyperscale_dc.json")]), 0)
        self.assertEqual(cli_main(["compare", "--scenario", "normal", "--duration", "120"]), 0)


if __name__ == "__main__":
    unittest.main()
