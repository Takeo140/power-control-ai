"""Comprehensive test suite for Power Control AI v1.0.0."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import power_ai as legacy_power_ai
from power_control_ai import (
    ActionType,
    AuditLogger,
    GeneratorUnit,
    GridConfig,
    GridSimulator,
    GridState,
    PowerControlAI,
    Severity,
    TelemetryStatus,
)
from power_control_ai.cli import main as cli_main


class TestConfig(unittest.TestCase):
    def test_presets_valid(self) -> None:
        self.assertEqual(GridConfig.default_50hz().validate(), [])
        self.assertEqual(GridConfig.japan_60hz().validate(), [])

    def test_json_configs_load(self) -> None:
        c50 = GridConfig.from_json_file(ROOT / "configs" / "default_50hz.json")
        c60 = GridConfig.from_json_file(ROOT / "configs" / "japan_60hz.json")
        self.assertEqual(c50.nominal_freq_hz, 50.0)
        self.assertEqual(c60.nominal_freq_hz, 60.0)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GridConfig.from_dict({"freq_deadband_hz": 0.5, "freq_normal_band_hz": 0.2})

    def test_unknown_config_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GridConfig.from_dict({"bogus_field": 123})


class TestSafetyInterlocks(unittest.TestCase):
    def setUp(self) -> None:
        self.ai = PowerControlAI(GridConfig.default_50hz())

    def test_estop_bypasses_control(self) -> None:
        d = self.ai.decide(GridState(freq_hz=49.0, load_mw=1200.0, estop_active=True))
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertEqual(d.actions[0].action, ActionType.SAFE_HOLD)
        self.assertIn("estop_active", d.interlocks_triggered)

    def test_operator_override(self) -> None:
        d = self.ai.decide(GridState(freq_hz=49.5, operator_override=True))
        self.assertEqual(d.severity, Severity.WARNING)
        self.assertEqual(d.actions[0].action, ActionType.SAFE_HOLD)
        self.assertIn("operator_override", d.interlocks_triggered)

    def test_nan_telemetry_fault(self) -> None:
        d = self.ai.decide(GridState(freq_hz=float("nan")))
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertIn("non_finite_telemetry", d.interlocks_triggered)

    def test_stale_telemetry_watchdog(self) -> None:
        d = self.ai.decide(GridState(telemetry_age_s=10.0))
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertIn("stale_telemetry", d.interlocks_triggered)

    def test_bad_quality_flag(self) -> None:
        d = self.ai.decide(GridState(telemetry_status=TelemetryStatus.BAD_QUALITY))
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertIn("bad_telemetry_quality", d.interlocks_triggered)

    def test_plausibility_fault(self) -> None:
        d = self.ai.decide(GridState(freq_hz=12.0, load_mw=-5.0))
        self.assertEqual(d.severity, Severity.FAULT)
        self.assertIn("sensor_plausibility_fault", d.interlocks_triggered)


class TestController(unittest.TestCase):
    def setUp(self) -> None:
        self.ai = PowerControlAI(GridConfig.default_50hz())

    def test_hold_within_bands(self) -> None:
        d = self.ai.decide(GridState())
        self.assertEqual(d.severity, Severity.NORMAL)
        self.assertEqual(d.actions[0].action, ActionType.HOLD)

    def test_low_freq_increases_gen_and_dispatches_bess(self) -> None:
        d = self.ai.decide(GridState(freq_hz=49.6, load_mw=900.0, gen_mw=800.0, bess_soc_pct=60.0))
        types = {a.action for a in d.actions}
        self.assertIn(ActionType.INCREASE_GENERATION, types)
        self.assertIn(ActionType.DISPATCH_BESS, types)
        self.assertEqual(d.severity, Severity.WARNING)

    def test_high_freq_decreases_gen_and_charges_bess(self) -> None:
        d = self.ai.decide(GridState(freq_hz=50.4, load_mw=700.0, gen_mw=800.0, bess_soc_pct=50.0))
        types = {a.action for a in d.actions}
        self.assertIn(ActionType.DECREASE_GENERATION, types)
        self.assertIn(ActionType.CHARGE_BESS, types)

    def test_oltc_cooldown_prevents_chattering(self) -> None:
        d1 = self.ai.decide(GridState(voltage_pu=0.92, timestamp_s=0.0))
        self.assertIn(ActionType.RAISE_TAP, {a.action for a in d1.actions})
        # Within cooldown (10s)
        d2 = self.ai.decide(GridState(voltage_pu=0.92, timestamp_s=5.0, tap_position=1))
        self.assertNotIn(ActionType.RAISE_TAP, {a.action for a in d2.actions})
        # After cooldown
        d3 = self.ai.decide(GridState(voltage_pu=0.92, timestamp_s=11.0, tap_position=1))
        self.assertIn(ActionType.RAISE_TAP, {a.action for a in d3.actions})

    def test_multi_unit_dispatch(self) -> None:
        units = (
            GeneratorUnit("G1", min_mw=100, max_mw=500, current_mw=400, max_ramp_mw_per_s=10),
            GeneratorUnit("G2", min_mw=100, max_mw=500, current_mw=400, max_ramp_mw_per_s=5),
        )
        d = self.ai.decide(GridState(freq_hz=49.7, load_mw=880.0, gen_mw=800.0, units=units))
        gen_actions = [a for a in d.actions if a.action == ActionType.INCREASE_GENERATION]
        self.assertEqual(len(gen_actions), 2)
        self.assertEqual({a.target_unit for a in gen_actions}, {"G1", "G2"})

    def test_tiered_overload_shed_and_restore(self) -> None:
        d_shed = self.ai.decide(GridState(load_mw=1200.0, gen_mw=1000.0))
        types = {a.action for a in d_shed.actions}
        self.assertIn(ActionType.SHED_NONCRITICAL_LOAD, types)
        self.assertIn(ActionType.SHED_CRITICAL_LOAD, types)
        self.assertEqual(d_shed.severity, Severity.CRITICAL)

        d_restore = self.ai.decide(
            GridState(load_mw=850.0, gen_mw=800.0, noncritical_shed_mw=50.0, freq_hz=50.0)
        )
        self.assertIn(ActionType.RESTORE_LOAD, {a.action for a in d_restore.actions})

    def test_audit_logger_writes_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "audit.jsonl"
            logger = AuditLogger(log_file)
            ai = PowerControlAI(audit_logger=logger)
            ai.decide(GridState())
            ai.decide(GridState(freq_hz=49.6, load_mw=900.0))
            self.assertEqual(len(logger), 2)
            lines = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            parsed = json.loads(lines[0])
            self.assertIn("decision_id", parsed)


class TestSimulator(unittest.TestCase):
    def test_load_step_converges(self) -> None:
        sim = GridSimulator(GridConfig.default_50hz())
        res = sim.run(scenario="load_step", steps=80, dt_s=1.0)
        self.assertEqual(res.fault_steps, 0)
        self.assertLess(abs(res.final_freq_hz - 50.0), 0.25)

    def test_sensor_fault_triggers_fault_steps(self) -> None:
        sim = GridSimulator(GridConfig.default_50hz())
        res = sim.run(scenario="sensor_fault", steps=30, dt_s=1.0)
        self.assertGreater(res.fault_steps, 0)

    def test_60hz_preset_simulation(self) -> None:
        sim = GridSimulator(GridConfig.japan_60hz())
        res = sim.run(scenario="gen_trip", steps=60, dt_s=1.0)
        self.assertLess(abs(res.final_freq_hz - 60.0), 0.35)


class TestCLIAndLegacyWrapper(unittest.TestCase):
    def test_legacy_wrapper_api(self) -> None:
        ai = legacy_power_ai.PowerControlAI()
        self.assertEqual(ai.decide(legacy_power_ai.State())["actions"][0]["action"], "hold")
        low = ai.decide(legacy_power_ai.State(freq_hz=49.6, load_mw=900))
        self.assertTrue(any(a["action"] == "increase_generation" for a in low["actions"]))
        ov = ai.decide(legacy_power_ai.State(load_mw=1100))
        self.assertTrue(any(a["action"] == "shed_noncritical_load" for a in ov["actions"]))

    def test_cli_validate_and_simulate_and_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_sim = Path(tmp) / "sim.csv"
            rc1 = cli_main(["validate-config", str(ROOT / "configs" / "default_50hz.json")])
            self.assertEqual(rc1, 0)

            rc2 = cli_main(["simulate", "--scenario", "load_step", "--steps", "20", "--csv-out", str(csv_sim)])
            self.assertEqual(rc2, 0)
            self.assertTrue(csv_sim.exists())

            in_csv = Path(tmp) / "telemetry.csv"
            out_jsonl = Path(tmp) / "decisions.jsonl"
            with in_csv.open("w", newline="", encoding="utf-8") as fp:
                w = csv.DictWriter(fp, fieldnames=["freq_hz", "voltage_pu", "load_mw", "gen_mw", "timestamp_s"])
                w.writeheader()
                w.writerow({"freq_hz": 50.0, "voltage_pu": 1.0, "load_mw": 800, "gen_mw": 800, "timestamp_s": 0})
                w.writerow({"freq_hz": 49.5, "voltage_pu": 0.94, "load_mw": 1050, "gen_mw": 850, "timestamp_s": 1})

            rc3 = cli_main(["batch", str(in_csv), "--output", str(out_jsonl)])
            self.assertEqual(rc3, 0)
            self.assertEqual(len(out_jsonl.read_text(encoding="utf-8").strip().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
