"""Run a selected analysis from configuration or command-line options."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Sequence

import yaml

from wecam import __version__
from wecam.config import load_config
from wecam.diagnostics import configure_logging
from wecam.exceptions import ConfigurationError, WECAMError
from wecam.execution import execute
from wecam.preflight import run_preflight
from wecam.data_io.files import FUTURE_INPUTS, find_result_directory, next_run_directory, require_files


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSES = ("historical", "historical_mc", "future", "future_mc", "attribution")


def _parser():
    parser = argparse.ArgumentParser(prog="wecam", description="WECAM water-energy-carbon analysis")
    parser.add_argument("--version", action="version", version=f"WECAM {__version__}")
    parser.add_argument("--analysis", choices=ANALYSES, help="override the analysis selected in the default configuration")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/default.yaml", help="main configuration")
    parser.add_argument("--check", action="store_true", help="check required inputs without simulating")
    parser.add_argument("--dry-run", action="store_true", help="show the selected calculation steps")
    parser.add_argument("--list-scenarios", action="store_true", help="show the six future scenario identities")
    parser.add_argument("--no-attribution", action="store_true", help="omit attribution after future uncertainty")
    parser.add_argument("--deterministic-output", type=Path, help="reuse a specified future deterministic result for future_mc")
    parser.add_argument("--source", type=Path, help="paired future result to use for attribution")
    parser.add_argument("--resume", action="store_true", help="resume an interrupted historical Monte Carlo calculation")
    parser.add_argument("--run-id", help="explicit historical Monte Carlo run name, required for --resume")
    return parser


def _project_path(path, root):
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _check(config):
    from wecam.scenarios.linked_pipeline import load_linked_config
    from wecam.uncertainty.registry import load_registry

    results = [item.to_dict() for item in run_preflight(config)]
    try:
        root, _, inputs, _ = load_linked_config(config.project_root / "configs/future.yaml")
        count = require_files(inputs, FUTURE_INPUTS)
        require_files(root / "data/manufacturing", ("baseline.csv",))
        load_registry(root / "parameters/historical_uncertainty.csv", expected_count=27)
        load_registry(root / "parameters/future_uncertainty.csv", expected_count=30)
        results.append({"check_id": "data.future", "status": "PASS", "message": f"{count} future inputs, manufacturing baseline and both uncertainty tables available"})
    except (WECAMError, OSError) as exc:
        results.append({"check_id": "data.future", "status": "FAIL", "message": str(exc)})
    for row in results:
        print(f"[{row['status']}] {row['check_id']}: {row['message']}")
    return 3 if any(row["status"] != "PASS" for row in results) else 0


def _historical(config, args, with_uncertainty):
    results = {}
    if not args.resume:
        deterministic = replace(config, run=replace(config.run, mode="deterministic", scenario="historical"))
        print("Running the historical inventory", flush=True)
        results["historical"] = execute(deterministic)["output_dir"]
        print(f"Historical results: {results['historical']}", flush=True)
    if with_uncertainty:
        mc = load_config(config.config_path, overlays=(config.project_root / "configs/historical_mc.yaml",))
        if args.run_id:
            mc = replace(mc, run=replace(mc.run, run_id=args.run_id))
        if args.resume and (not args.run_id or args.run_id == "auto"):
            raise ConfigurationError("--resume requires an explicit --run-id")
        print("Running historical uncertainty", flush=True)
        results["historical_mc"] = execute(mc, resume=args.resume)["output_dir"]
        print(f"Historical uncertainty results: {results['historical_mc']}", flush=True)
    return results


def _attribution(root, source):
    from wecam.scenarios.attribution import run_attribution

    source = find_result_directory(source, ("run_manifest.json", "source_draws.csv", "sample_national.npz"))
    output = next_run_directory(root / "outputs/attribution")
    print(f"Attribution input: {source}", flush=True)
    run_attribution(source, output, project_root=root)
    print(f"Attribution results: {output}", flush=True)
    return str(output)


def _future(root, args, with_uncertainty, include_attribution):
    from wecam.scenarios.integrated import run_integrated
    from wecam.scenarios.integrated_mc import run_integrated_mc

    results = {}
    if args.deterministic_output is not None:
        deterministic = _project_path(args.deterministic_output, root)
    else:
        print("Running the six future scenarios", flush=True)
        deterministic = Path(run_integrated(root / "configs/future.yaml")["output"])
        print(f"Future results: {deterministic}", flush=True)
    results["future"] = str(deterministic)
    if with_uncertainty:
        print("Running paired future uncertainty", flush=True)
        paired = run_integrated_mc(root / "configs/future_mc.yaml", deterministic_override=deterministic)
        results["future_mc"] = paired["output"]
        print(f"Future uncertainty results: {paired['output']}", flush=True)
        if include_attribution:
            results["attribution"] = _attribution(root, Path(paired["output"]))
    return results


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.list_scenarios:
            from wecam.scenarios.registry import SCENARIOS
            print(json.dumps([row.__dict__ for row in SCENARIOS], indent=2))
            return 0
        path = _project_path(args.config, PROJECT_ROOT)
        config = load_config(path)
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
        analysis = args.analysis or settings["analysis"]
        include_attribution = settings["include_attribution"] and not args.no_attribution
        if args.resume and analysis != "historical_mc":
            raise ConfigurationError("--resume is available only for historical_mc")
        if args.run_id and analysis != "historical_mc":
            raise ConfigurationError("--run-id is available only for historical_mc")
        if args.deterministic_output and analysis != "future_mc":
            raise ConfigurationError("--deterministic-output is available only for future_mc")
        if args.source and analysis != "attribution":
            raise ConfigurationError("--source is available only for attribution")
        if args.check:
            return _check(config)
        if args.dry_run:
            steps = {"historical": ["historical"], "historical_mc": ["historical", "historical_mc"], "future": ["future"], "future_mc": ["future", "future_mc"], "attribution": ["attribution"]}[analysis]
            if args.resume:
                steps.remove("historical")
            if analysis == "future_mc":
                if args.deterministic_output:
                    steps.remove("future")
                if include_attribution:
                    steps.append("attribution")
            print(json.dumps({"model_version": __version__, "analysis": analysis, "steps": steps}, indent=2))
            return 0
        configure_logging(config.logging.level, config.logging.structured)
        if analysis.startswith("historical"):
            _historical(config, args, analysis == "historical_mc")
        elif analysis.startswith("future"):
            _future(config.project_root, args, analysis == "future_mc", include_attribution)
        else:
            source = _project_path(args.source, config.project_root) if args.source else config.project_root / "outputs/future_mc"
            _attribution(config.project_root, source)
        return 0
    except (WECAMError, OSError, yaml.YAMLError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return getattr(exc, "exit_code", 2)
