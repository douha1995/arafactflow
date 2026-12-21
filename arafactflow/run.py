"""Command-line runner for AraFactFlow experiments on any machine.

Examples:
    python -m arafactflow.run check --data-root ./data
    python -m arafactflow.run prefetch --backbones silma
    python -m arafactflow.run e1 --backbones silma allam fanar
    python -m arafactflow.run all --backbones silma

Precedence for settings: CLI flag > shell environment > .env file > defaults.
Path flags set environment variables *before* the rest of the package is
imported, because ``arafactflow.config`` reads them at import time.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

BACKBONE_CHOICES = ("allam", "silma", "fanar")
COMMANDS = (
    "check",
    "prefetch",
    "e0",
    "e1",
    "e2",
    "e2b",
    "e3",
    "e4e5",
    "e7",
    "sig",
    "e8e9",
    "e10e11",
    "score",
    "tables",
    "all",
)
ALL_SEQUENCE = ("prefetch", "e1", "e2", "e2b", "e3", "e4e5", "e7", "sig", "e8e9", "e10e11", "tables")

log = logging.getLogger("arafactflow")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arafactflow",
        description="Run AraFactFlow experiments (paper Sec 3-5) on any GPU machine.",
    )
    p.add_argument("command", choices=COMMANDS, help="experiment or utility to run")
    p.add_argument(
        "--backbones",
        nargs="+",
        choices=BACKBONE_CHOICES,
        default=["silma"],
        help="LLM backbones to run, one after another (default: silma)",
    )
    p.add_argument("--data-root", help="folder containing the three datasets (default ./data)")
    p.add_argument("--working-dir", help="output folder for cache/results/adapters (default ./working)")
    p.add_argument("--env-file", help="path to a .env file with SERPER_API_KEY / HF_TOKEN")
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="limit samples for e0 / e7 (smoke tests)",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="e2 / e2b: reuse saved LoRA adapters instead of training again",
    )
    p.add_argument(
        "--cost-n",
        type=int,
        default=None,
        help="e8e9: number of validation claims (paper: 100)",
    )
    return p


def apply_path_flags(args: argparse.Namespace) -> None:
    """Export flags as environment variables before importing arafactflow.config."""
    if args.env_file:
        os.environ["ARAFACTFLOW_ENV_FILE"] = args.env_file
    if args.data_root:
        os.environ["ARAFACTFLOW_DATA_ROOT"] = args.data_root
    if args.working_dir:
        os.environ["ARAFACTFLOW_WORKING_DIR"] = args.working_dir


def setup_logging(command: str):
    from .config import LOGS_DIR, ensure_dirs

    ensure_dirs()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"{command}_{stamp}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.info("log file: %s", log_path)
    return log_path


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_check(args: argparse.Namespace) -> int:
    from .config import describe_environment
    from .data import (
        assert_table2_counts,
        discover_dataset_files,
        load_all_datasets,
        split_all,
        summarize_labels,
    )

    info = describe_environment()
    log.info("environment:\n%s", json.dumps(info, indent=2))
    problems = []
    if not info.get("cuda_available"):
        problems.append("No CUDA GPU detected (LLM backbones need one).")
    if not info.get("serper_api_key_set"):
        problems.append("SERPER_API_KEY is not set (needed for retrieval experiments).")
    if not info.get("data_root_exists"):
        problems.append(f"Data root does not exist: {info['data_root']}")
    else:
        found = discover_dataset_files()
        for name, files in found.items():
            log.info("dataset %-9s candidate files: %s", name, [str(f) for f in files] or "NONE")
            if not files:
                problems.append(f"No files discovered for dataset '{name}'.")
        if not any(p.startswith("No files") for p in problems):
            datasets = load_all_datasets()
            report = assert_table2_counts(datasets)
            log.info("Table 2 comparison:\n%s", json.dumps(report, indent=2, default=str))
            log.info("label summaries: %s", {k: summarize_labels(v) for k, v in datasets.items()})
            splits = split_all(datasets)
            log.info(
                "split sizes (stratified 70/10/20, seed 42): %s",
                {name: {s: len(v) for s, v in sp.items()} for name, sp in splits.items()},
            )
            for name, r in report.items():
                if not r["ok"]:
                    problems.append(f"Dataset '{name}' size differs from Table 2: {r['got']} vs {r['expected']}")
    if problems:
        for pr in problems:
            log.warning("PROBLEM: %s", pr)
        return 1
    log.info("check passed")
    return 0


def run_command(command: str, args: argparse.Namespace) -> None:
    # Lazy import: heavy modules read config (paths) at import time.
    from . import evaluate as ev

    backbones = list(args.backbones)
    t0 = time.perf_counter()
    log.info("=== %s | backbones=%s ===", command, backbones)

    if command == "prefetch":
        for b in backbones:
            log.info("prefetch result: %s", ev.prefetch_search_cache(model_key=b))
    elif command == "e0":
        for b in backbones:
            res = ev.run_e0_hyperparam_grid(model_key=b, max_samples=args.max_samples)
            log.info("E0 best (%s): %s", b, res["best"])
    elif command == "e1":
        out = ev.run_e1_main(model_keys=backbones)
        log.info("E1 finished: %d runs", len(out))
    elif command == "e2":
        out = ev.run_e2_lora(model_keys=backbones, skip_train=args.skip_train)
        log.info("E2 finished: %d runs", len(out))
    elif command == "e2b":
        out = ev.run_e2b_indomain_lora(model_keys=backbones, skip_train=args.skip_train)
        log.info("E2b (in-domain LoRA) finished: %d runs", len(out))
    elif command == "e3":
        res = ev.run_e3_stability(model_keys=backbones)
        log.info("E3 summary: %s", json.dumps(res, default=str)[:2000])
    elif command == "e4e5":
        ev.run_e4_e5_ablations(model_keys=backbones)
        log.info("E4/E5 finished")
    elif command == "e7":
        res = ev.run_e7_embeddings(model_keys=backbones, max_samples=args.max_samples)
        log.info("E7: %s", json.dumps(res, default=str)[:2000])
    elif command == "sig":
        res = ev.run_significance(model_keys=backbones)
        log.info("significance: %s", json.dumps(res, default=str)[:2000])
    elif command == "e8e9":
        for b in backbones:
            kwargs = {"n": args.cost_n} if args.cost_n else {}
            summary = ev.run_e8_e9_cost(model_key=b, force_live=True, **kwargs)
            log.info("E8/E9 (%s): %s", b, json.dumps(summary, default=str)[:2000])
    elif command == "e10e11":
        for b in backbones:
            log.info("E10/E11 (%s): %s", b, ev.run_e10_e11_manual_exports(model_key=b))
    elif command == "score":
        log.info("manual annotation scores: %s", json.dumps(ev.score_manual_annotations(), indent=2, default=str))
    elif command == "tables":
        tables = ev.aggregate_tables()
        if not tables:
            log.warning("No result files found yet under the working directory.")
        for name, df in tables.items():
            log.info("==== %s ====\n%s", name, df.to_string(index=False))
    else:  # pragma: no cover
        raise ValueError(command)
    log.info("=== %s done in %.1f s ===", command, time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    apply_path_flags(args)
    setup_logging(args.command)

    if args.command == "check":
        return cmd_check(args)

    commands = ALL_SEQUENCE if args.command == "all" else (args.command,)
    for command in commands:
        try:
            run_command(command, args)
        except Exception:
            log.exception("command '%s' failed", command)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
