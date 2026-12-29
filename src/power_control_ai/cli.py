"""Command-line interface for Power Control AI."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Sequence

from .audit import AuditLogger
from .config import GridConfig
from .controller import PowerControlAI
from .models import GridState
from .simulator import SCENARIOS, GridSimulator


def _load_config(path: str | None, preset: str) -> GridConfig:
    if path:
        return GridConfig.from_json_file(path)
    if preset == "60hz":
        return GridConfig.japan_60hz()
    return GridConfig.default_50hz()


def _cmd_decide(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config, args.preset)
    audit = AuditLogger(args.audit_log) if args.audit_log else None
    ai = PowerControlAI(config=cfg, audit_logger=audit)

    if args.state_json:
        state = GridState.from_dict(json.loads(args.state_json))
    else:
        state = GridState(
            freq_hz=args.freq,
            voltage_pu=args.voltage,
            load_mw=args.load,
            gen_mw=args.gen,
            tap_position=args.tap,
            bess_soc_pct=args.bess_soc,
        )

    decision = ai.decide(state)
    print(json.dumps(decision.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config, args.preset)
    audit = AuditLogger(args.audit_log) if args.audit_log else None
    ai = PowerControlAI(config=cfg, audit_logger=audit)
    sim = GridSimulator(config=cfg)
    result = sim.run(scenario=args.scenario, steps=args.steps, dt_s=args.dt, controller=ai)

    if args.csv_out:
        out = Path(args.csv_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "t_s",
                    "freq_hz",
                    "voltage_pu",
                    "load_mw",
                    "gen_mw",
                    "shed_mw",
                    "tap_position",
                    "severity",
                    "primary_action",
                ],
            )
            writer.writeheader()
            for s in result.steps:
                writer.writerow(s.__dict__)

    print(json.dumps(result.summary(), indent=2, ensure_ascii=False))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config, args.preset)
    audit = AuditLogger(args.audit_log) if args.audit_log else None
    ai = PowerControlAI(config=cfg, audit_logger=audit)

    in_path = Path(args.input)
    rows: list[dict] = []
    if in_path.suffix.lower() == ".jsonl":
        for line in in_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    else:
        with in_path.open("r", newline="", encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))

    counts = {"normal": 0, "warning": 0, "critical": 0, "fault": 0}
    decisions = []
    for row in rows:
        state = GridState.from_dict(row)
        d = ai.decide(state)
        counts[d.severity.value] += 1
        decisions.append(d.to_dict())

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fp:
            for d in decisions:
                fp.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(json.dumps({"processed": len(decisions), "severity_counts": counts}, indent=2, ensure_ascii=False))
    return 0


def _cmd_validate_config(args: argparse.Namespace) -> int:
    try:
        cfg = GridConfig.from_json_file(args.path)
    except Exception as exc:
        print(json.dumps({"valid": False, "error": str(exc)}, indent=2, ensure_ascii=False))
        return 1
    print(json.dumps({"valid": True, "name": cfg.name, "nominal_freq_hz": cfg.nominal_freq_hz}, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="power-control-ai",
        description="Simulation & advisory power control kernel (not for certified real-grid operation).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dec = sub.add_parser("decide", help="Evaluate a single telemetry state.")
    p_dec.add_argument("--config", help="Path to JSON GridConfig file.")
    p_dec.add_argument("--preset", choices=["50hz", "60hz"], default="50hz")
    p_dec.add_argument("--state-json", help="Raw GridState JSON string.")
    p_dec.add_argument("--freq", type=float, default=50.0)
    p_dec.add_argument("--voltage", type=float, default=1.0)
    p_dec.add_argument("--load", type=float, default=800.0)
    p_dec.add_argument("--gen", type=float, default=800.0)
    p_dec.add_argument("--tap", type=int, default=0)
    p_dec.add_argument("--bess-soc", type=float, default=None)
    p_dec.add_argument("--audit-log", help="Optional JSONL audit log path.")
    p_dec.set_defaults(func=_cmd_decide)

    p_sim = sub.add_parser("simulate", help="Run a closed-loop dynamic simulation scenario.")
    p_sim.add_argument("--config", help="Path to JSON GridConfig file.")
    p_sim.add_argument("--preset", choices=["50hz", "60hz"], default="50hz")
    p_sim.add_argument("--scenario", choices=sorted(SCENARIOS), default="load_step")
    p_sim.add_argument("--steps", type=int, default=60)
    p_sim.add_argument("--dt", type=float, default=1.0)
    p_sim.add_argument("--csv-out", help="Write time-series CSV to path.")
    p_sim.add_argument("--audit-log", help="Optional JSONL audit log path.")
    p_sim.set_defaults(func=_cmd_simulate)

    p_batch = sub.add_parser("batch", help="Replay CSV/JSONL telemetry and emit decisions.")
    p_batch.add_argument("input", help="Input CSV or JSONL telemetry file.")
    p_batch.add_argument("--output", help="Output JSONL decisions path.")
    p_batch.add_argument("--config", help="Path to JSON GridConfig file.")
    p_batch.add_argument("--preset", choices=["50hz", "60hz"], default="50hz")
    p_batch.add_argument("--audit-log", help="Optional JSONL audit log path.")
    p_batch.set_defaults(func=_cmd_batch)

    p_val = sub.add_parser("validate-config", help="Validate a JSON GridConfig file.")
    p_val.add_argument("path", help="Path to JSON config file.")
    p_val.set_defaults(func=_cmd_validate_config)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
