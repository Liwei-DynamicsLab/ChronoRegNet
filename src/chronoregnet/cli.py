"""Command-line entry points for ChronoRegNet."""

from __future__ import annotations

import argparse
import importlib

from . import __version__

COMMANDS = {
    ("phase", "train"): ("chronoregnet.clockvae.train", []),
    ("phase", "infer"): ("chronoregnet.clockvae.infer", []),
    ("pool",): ("chronoregnet.pooling", []),
    ("skeleton", "build"): ("chronoregnet.skeleton.cli", ["build"]),
    ("skeleton", "preflight"): ("chronoregnet.skeleton.cli", ["preflight"]),
    ("grn", "fit"): ("chronoregnet.circagrn.run_stage2", []),
    ("grn", "check"): ("chronoregnet.circagrn.check_inputs", []),
    ("grn", "export"): ("chronoregnet.circagrn.export_edges", []),
    ("grn", "bootstrap"): ("chronoregnet.circagrn.bootstrap_edges", []),
    ("grn", "recover"): ("chronoregnet.circagrn.recover_interruption", []),
    ("prepare", "observation"): ("chronoregnet.circagrn.prepare_observation_blockwise", []),
    ("prepare", "metadata"): ("chronoregnet.circagrn.prepare_metadata", []),
    ("plot", "history"): ("chronoregnet.plot.diagnostics", ["history"]),
    ("plot", "phase"): ("chronoregnet.plot.diagnostics", ["phase"]),
    ("run",): ("chronoregnet.workflows.runner", []),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chronoregnet", description="Circadian phase and continuous GRN inference."
    )
    parser.add_argument("--version", action="version", version=f"ChronoRegNet {__version__}")
    groups = parser.add_subparsers(dest="command", required=True)
    nested = {}
    for key, target in COMMANDS.items():
        if len(key) == 1:
            leaf = groups.add_parser(key[0], add_help=False)
        else:
            if key[0] not in nested:
                group = groups.add_parser(key[0])
                nested[key[0]] = group.add_subparsers(dest="action", required=True)
            leaf = nested[key[0]].add_parser(key[1], add_help=False)
        leaf.set_defaults(target=target)
    return parser


def main(argv: list[str] | None = None) -> int:
    args, remaining = build_parser().parse_known_args(argv)
    module_name, prefix = args.target
    result = importlib.import_module(module_name).main([*prefix, *remaining])
    return result if isinstance(result, int) else 0
