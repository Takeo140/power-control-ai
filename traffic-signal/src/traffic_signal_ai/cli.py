"""Command-line interface for Traffic Signal AI."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Sequence

from .audit import AuditLogger
from .config import IntersectionConfig
from .controller import TrafficSignalAI
from .models import IntersectionState
from .simulator import SCENARIOS, TrafficSimulator, compare_fixed_vs_ai


def _load_config(path: str | None, preset: str) -> IntersectionConfig:
    if path:
        return IntersectionConfig.from_json_file(path)
    if preset == "scramble":
        return IntersectionConfig.scramble_crossing()
    return IntersectionConfig.standard_4way()


def _cmd_decide(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config, args.preset)
    audit = AuditLogger(args.audit_log) if args.audit_log else None
    ai = TrafficSignalAI(config=cfg, audit_logger=audit)
    state = IntersectionState.from_dict(json.loads(args.state_json))
    print(json.dumps(ai.decide(state).to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config, args.preset)
    sim = TrafficSimulator(config=cfg)
    result = sim.run(
        scenario=args.scenario,
        duration_s=args.duration,
        use_fixed_time=args.fixed_time,
    )
    if args.csv_out:
        out = Path(args.csv_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "t_s",
                    "phase",
                    "stage",
                    "mode",
                    "queue_ns",
                    "queue_ew",
                    "total_queue",
                    "peds_waiting",
                    "served_veh",
                    "severity",
                ],
            )
            writer.writeheader()
            for s in result.steps:
                writer.writerow(s.__dict__)
    print(json.dumps(result.summary(), indent=2, ensure_ascii=False))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config, args.preset)
    report = compare_fixed_vs_ai(scenario=args.scenario, duration_s=args.duration, config=cfg)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config, args.preset)
    audit = AuditLogger(args.audit_log) if args.audit_log else None
    ai = TrafficSignalAI(config=cfg, audit_logger=audit)

    lines = Path(args.input).read_text(encoding="utf-8").splitlines()
    decisions = []
    modes: dict[str, int] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        d = ai.decide(IntersectionState.from_dict(json.loads(line)))
        modes[d.mode.value] = modes.get(d.mode.value, 0) + 1
        decisions.append(d.to_dict())

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fp:
            for d in decisions:
                fp.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(json.dumps({"processed": len(decisions), "mode_counts": modes}, indent=2, ensure_ascii=False))
    return 0


def _cmd_validate_config(args: argparse.Namespace) -> int:
    try:
        cfg = IntersectionConfig.from_json_file(args.path)
    except Exception as exc:
        print(json.dumps({"valid": False, "error": str(exc)}, indent=2, ensure_ascii=False))
        return 1
    print(json.dumps({"valid": True, "name": cfg.name}, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="traffic-signal-ai",
        description="Urban traffic signal control AI (simulation / advisory only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dec = sub.add_parser("decide", help="Evaluate one IntersectionState JSON.")
    p_dec.add_argument("--state-json", required=True)
    p_dec.add_argument("--config")
    p_dec.add_argument("--preset", choices=["standard", "scramble"], default="standard")
    p_dec.add_argument("--audit-log")
    p_dec.set_defaults(func=_cmd_decide)

    p_sim = sub.add_parser("simulate", help="Run a traffic simulation scenario.")
    p_sim.add_argument("--scenario", choices=sorted(SCENARIOS), default="morning_rush")
    p_sim.add_argument("--duration", type=int, default=300)
    p_sim.add_argument("--fixed-time", action="store_true")
    p_sim.add_argument("--config")
    p_sim.add_argument("--preset", choices=["standard", "scramble"], default="standard")
    p_sim.add_argument("--csv-out")
    p_sim.set_defaults(func=_cmd_simulate)

    p_cmp = sub.add_parser("compare", help="Benchmark Fixed-Time vs Adaptive AI.")
    p_cmp.add_argument("--scenario", choices=sorted(SCENARIOS), default="morning_rush")
    p_cmp.add_argument("--duration", type=int, default=300)
    p_cmp.add_argument("--config")
    p_cmp.add_argument("--preset", choices=["standard", "scramble"], default="standard")
    p_cmp.set_defaults(func=_cmd_compare)

    p_bat = sub.add_parser("batch", help="Replay JSONL telemetry and output decisions.")
    p_bat.add_argument("input")
    p_bat.add_argument("--output")
    p_bat.add_argument("--config")
    p_bat.add_argument("--preset", choices=["standard", "scramble"], default="standard")
    p_bat.add_argument("--audit-log")
    p_bat.set_defaults(func=_cmd_batch)

    p_val = sub.add_parser("validate-config", help="Validate an IntersectionConfig JSON file.")
    p_val.add_argument("path")
    p_val.set_defaults(func=_cmd_validate_config)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
