"""``lio`` command line: bench, gate, cost, report, hardware."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

from lio.config import get_settings
from lio.container import resolve_path
from lio.cost import (
    ApiPrice,
    HardwareProfile,
    api_usd_per_mtok_output,
    cost_markdown,
    cost_rows,
    load_api_prices,
    load_profiles,
    usd_per_mtok,
)
from lio.observability import configure_logging


def _quiet_ml() -> None:
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)


def _profiles_and_apis() -> tuple[list[HardwareProfile], list[ApiPrice]]:
    s = get_settings()
    return load_profiles(resolve_path(s.hardware_profiles)), load_api_prices(resolve_path(s.api_pricing))


def cmd_bench(args: argparse.Namespace) -> int:
    _quiet_ml()
    from lio.report import write_report
    from lio.runner import run_suite
    from lio.suite import load_suite

    suite_path = args.suite or get_settings().suite
    suite = load_suite(resolve_path(suite_path))
    if args.repeats:
        suite.repeats = args.repeats
    report = run_suite(suite, suite_path=suite_path, only=args.only)
    profiles, apis = _profiles_and_apis()
    paths = write_report(report, args.out, profiles=profiles, apis=apis, charts=not args.no_charts)
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    from lio.gate import check_report
    from lio.report import load_report

    out = Path(args.report_dir)
    rep = load_report(out / "report.json")
    res = check_report(rep, required=args.require or [], out_dir=out, require_charts=args.require_charts)
    for w in res.warnings:
        print(f"WARN  {w}")
    for f in res.failures:
        print(f"FAIL  {f}")
    ok_rows = sum(r.status == "ok" for r in rep.results)
    print(
        f"gate: {'PASS' if res.ok else 'FAIL'} ({ok_rows} ok rows, "
        f"{len(rep.results) - ok_rows} not run/error, "
        f"{len(res.warnings)} warnings)"
    )
    return 0 if res.ok else 1


def cmd_cost(args: argparse.Namespace) -> int:
    profiles, apis = _profiles_and_apis()
    if args.tps is not None:
        if args.hourly is None:
            print("--hourly is required with --tps", file=sys.stderr)
            return 2
        cost = usd_per_mtok(args.hourly, args.tps, args.utilization)
        print(
            json.dumps(
                {
                    "tps": args.tps,
                    "hourly_usd": args.hourly,
                    "utilization": args.utilization,
                    "usd_per_mtok": round(cost, 4),
                    "source": "user input (not measured)",
                },
                indent=2,
            )
        )
        for a in apis:
            print(
                f"  vs {a.name}: {api_usd_per_mtok_output(a, args.input_ratio):.2f} "
                "$/1M output tokens (blended)"
            )
        return 0
    report = None
    if args.report:
        from lio.report import load_report

        report = load_report(args.report)
    print(cost_markdown(cost_rows(report, profiles), apis, args.input_ratio))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from lio.report import load_report, write_report

    rep = load_report(args.json)
    profiles, apis = _profiles_and_apis()
    for k, p in write_report(rep, args.out or Path(args.json).parent, profiles=profiles, apis=apis).items():
        print(f"{k}: {p}")
    return 0


def cmd_hardware(_: argparse.Namespace) -> int:
    from lio import hardware

    print(hardware.collect().model_dump_json(indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lio", description="LLM inference optimization lab")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="run a benchmark suite and write JSON/Markdown/PNG reports")
    b.add_argument("--suite", help="suite YAML (default: LIO_SUITE)")
    b.add_argument("--out", default="reports/latest")
    b.add_argument("--only", nargs="*", help="run only these experiments")
    b.add_argument("--repeats", type=int, default=0, help="override the suite's repeats")
    b.add_argument("--no-charts", action="store_true")
    b.set_defaults(fn=cmd_bench)

    g = sub.add_parser("gate", help="validate a report directory (CI)")
    g.add_argument("--report-dir", default="reports/latest")
    g.add_argument("--require", nargs="*", help="experiments that must have successful rows")
    g.add_argument("--require-charts", action="store_true")
    g.set_defaults(fn=cmd_gate)

    c = sub.add_parser("cost", help="$/1M tokens from a report or from typed-in throughput")
    c.add_argument("--report", help="report.json to take measured throughput from")
    c.add_argument("--tps", type=float, help="tokens/sec (assumed, not measured)")
    c.add_argument("--hourly", type=float, help="hardware $/hour")
    c.add_argument("--utilization", type=float, default=1.0)
    c.add_argument("--input-ratio", type=float, default=3.0, help="input tokens per output token for APIs")
    c.set_defaults(fn=cmd_cost)

    r = sub.add_parser("report", help="re-render Markdown/charts from a report.json")
    r.add_argument("json")
    r.add_argument("--out")
    r.set_defaults(fn=cmd_report)

    h = sub.add_parser("hardware", help="print the hardware record embedded in reports")
    h.set_defaults(fn=cmd_hardware)
    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging(get_settings().env)
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
