"""Command-line interface for Expert-Committee Audit Screening."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, List, Optional, Union


CORE_DEPENDENCIES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "imblearn",
    "openpyxl",
]

OPTIONAL_DEPENDENCIES = [
    "xgboost",
    "catboost",
    "lightgbm",
    "torch",
    "nflows",
    "ctgan",
    "tabpfn",
]


def _read_json_config(path: Optional[str]) -> dict[str, Any]:
    if not path:
        return {}
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_seeds(value: Optional[Union[str, List[int]]]):
    if value is None:
        return None
    if isinstance(value, list):
        return [int(v) for v in value]
    value = str(value).strip()
    if not value:
        return None
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _first_nonempty(*values):
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _dependency_status(names: list[str]) -> dict[str, bool]:
    return {name: importlib.util.find_spec(name) is not None for name in names}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ecas",
        description=(
            "Expert-Committee Audit Screening, a sample acceptance layer "
            "for imbalanced tabular classification."
        ),
    )
    subparsers = parser.add_subparsers(dest="command")

    run_ads = subparsers.add_parser(
        "run-ads",
        help="Run the ADS crash injury severity reproduction workflow.",
    )
    run_ads.add_argument("--config", help="Optional JSON config file.")
    run_ads.add_argument("--excel-path", help="Path to the cleaned ADS Excel table.")
    run_ads.add_argument("--output-dir", help="Base directory for run outputs. Default: outputs/.")
    run_ads.add_argument(
        "--tabpfn-checkpoint",
        help="Local TabPFN checkpoint path. Required to include TabPFN candidates.",
    )
    run_ads.add_argument("--seeds", help="Comma-separated random seeds, for example 42,52,62,72,82.")
    run_ads.add_argument("--workflow-name", default=None, help="Prefix used for output CSV/JSON files.")
    run_ads.add_argument("--quiet", action="store_true", help="Reduce progress logging.")

    doctor = subparsers.add_parser(
        "doctor",
        help="Check installed dependencies and runtime configuration.",
    )
    doctor.add_argument("--json", action="store_true", help="Print machine-readable status.")

    return parser


def run_doctor(json_output: bool = False):
    core = _dependency_status(CORE_DEPENDENCIES)
    optional = _dependency_status(OPTIONAL_DEPENDENCIES)
    payload = {
        "core_dependencies": core,
        "optional_dependencies": optional,
        "tabpfn_checkpoint_env_set": bool(os.environ.get("ECAS_TABPFN_CHECKPOINT")),
        "excel_path_env_set": bool(os.environ.get("ECAS_EXCEL_PATH")),
        "output_dir_env_set": bool(os.environ.get("ECAS_OUTPUT_DIR")),
    }

    if json_output:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return payload

    print("Core dependencies")
    for name, ok in core.items():
        print(f"  {name}: {'ok' if ok else 'missing'}")
    print("\nOptional dependencies")
    for name, ok in optional.items():
        print(f"  {name}: {'ok' if ok else 'missing'}")
    print("\nEnvironment")
    print(f"  ECAS_EXCEL_PATH: {'set' if payload['excel_path_env_set'] else 'not set'}")
    print(f"  ECAS_OUTPUT_DIR: {'set' if payload['output_dir_env_set'] else 'not set'}")
    print(f"  ECAS_TABPFN_CHECKPOINT: {'set' if payload['tabpfn_checkpoint_env_set'] else 'not set'}")
    return payload


def run_ads_command(args: argparse.Namespace):
    cfg = _read_json_config(args.config)

    excel_path = _first_nonempty(args.excel_path, cfg.get("excel_path"), os.environ.get("ECAS_EXCEL_PATH"))
    if not excel_path:
        raise SystemExit("Provide --excel-path, set ECAS_EXCEL_PATH, or set excel_path in the JSON config.")

    output_dir = _first_nonempty(args.output_dir, cfg.get("output_dir"), os.environ.get("ECAS_OUTPUT_DIR"), "outputs")
    tabpfn_checkpoint = _first_nonempty(
        args.tabpfn_checkpoint,
        cfg.get("tabpfn_checkpoint"),
        os.environ.get("ECAS_TABPFN_CHECKPOINT"),
    )
    seeds = _parse_seeds(_first_nonempty(args.seeds, cfg.get("seeds")))
    workflow_name = _first_nonempty(args.workflow_name, cfg.get("workflow_name"))
    verbose = False if args.quiet else bool(cfg.get("verbose", True))

    from . import ads_workflow

    ads_workflow.configure_runtime(
        excel_path=excel_path,
        output_dir=output_dir,
        seeds=seeds,
        tabpfn_checkpoint=tabpfn_checkpoint,
        workflow_name=workflow_name,
        verbose=verbose,
    )
    return ads_workflow.run_workflow(seeds=seeds)


def main(argv: Optional[List[str]] = None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        return run_doctor(json_output=args.json)
    if args.command == "run-ads":
        return run_ads_command(args)

    parser.print_help()
    return None


if __name__ == "__main__":
    main()
