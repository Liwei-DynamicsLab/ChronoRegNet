from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .scheme2 import (
    Scheme2Error,
    align_universe_to_candidate_edges,
    assemble_six_zt_predictions,
    compare_scheme2_summaries,
    evaluate_scheme2,
    export_gt_matrices,
    export_prediction_6zt_matrix,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Export and evaluate the supplementary six-ZT Benchmark Scheme 2."
    )
    commands = result.add_subparsers(dest="command", required=True)

    align = commands.add_parser("align-universe")
    align.add_argument("--gt-edges", type=Path, required=True)
    align.add_argument("--candidate-edges", type=Path, required=True)
    align.add_argument("--output", type=Path, required=True)
    align.add_argument("--cell-types", nargs="+", required=True)
    align.add_argument("--scenario")
    align.add_argument("--seed")
    align.add_argument("--candidate-source-column")
    align.add_argument("--candidate-target-column")

    export = commands.add_parser("export-gt")
    export.add_argument("--universe", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--cell-types", nargs="+", required=True)
    export.add_argument("--scenario")
    export.add_argument("--seed")

    export_prediction = commands.add_parser("export-prediction")
    export_prediction.add_argument("--universe", type=Path, required=True)
    export_prediction.add_argument("--prediction", type=Path, required=True)
    export_prediction.add_argument("--output", type=Path, required=True)
    export_prediction.add_argument("--method-id", required=True)
    export_prediction.add_argument(
        "--method-kind",
        choices=(
            "score_only",
            "static_signed",
            "continuous_fourier",
            "six_zt",
            "six_zt_signed",
        ),
        required=True,
    )
    export_prediction.add_argument("--cell-type", required=True)
    export_prediction.add_argument("--scenario")
    export_prediction.add_argument("--seed")
    export_prediction.add_argument("--source-column")
    export_prediction.add_argument("--target-column")
    export_prediction.add_argument("--score-column")
    export_prediction.add_argument("--weight-column")
    export_prediction.add_argument("--target-axis", type=Path)

    assemble = commands.add_parser("assemble-six-zt")
    assemble.add_argument("--universe", type=Path, required=True)
    assemble.add_argument(
        "--prediction-zt",
        action="append",
        metavar="ZT=CSV",
        required=True,
        help="Repeat exactly six times, for example ZT0=celloracle_ZT0.csv.",
    )
    assemble.add_argument("--output", type=Path, required=True)
    assemble.add_argument("--method-id", required=True)
    assemble.add_argument("--cell-type", required=True)
    assemble.add_argument("--scenario")
    assemble.add_argument("--seed")
    assemble.add_argument("--source-column")
    assemble.add_argument("--target-column")
    assemble.add_argument("--score-column")
    assemble.add_argument("--weight-column")
    assemble.add_argument("--target-axis", type=Path)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--universe", type=Path, required=True)
    evaluate.add_argument("--prediction", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--method-id", required=True)
    evaluate.add_argument(
        "--method-kind",
        choices=(
            "score_only",
            "static_signed",
            "continuous_fourier",
            "six_zt",
            "six_zt_signed",
        ),
        required=True,
    )
    evaluate.add_argument("--cell-type", required=True)
    evaluate.add_argument("--scenario")
    evaluate.add_argument("--seed")
    evaluate.add_argument("--source-column")
    evaluate.add_argument("--target-column")
    evaluate.add_argument("--score-column")
    evaluate.add_argument("--weight-column")
    evaluate.add_argument("--target-axis", type=Path)
    evaluate.add_argument("--sparsity", type=float, default=0.01)
    evaluate.add_argument(
        "--selection-policy",
        choices=("global_rms", "per_zt"),
        default="global_rms",
    )

    compare = commands.add_parser("compare")
    compare.add_argument("--summaries", type=Path, nargs="+", required=True)
    compare.add_argument("--output", type=Path, required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        if arguments.command == "align-universe":
            value = align_universe_to_candidate_edges(
                gt_edges_path=arguments.gt_edges,
                candidate_edges_path=arguments.candidate_edges,
                output_dir=arguments.output,
                cell_types=arguments.cell_types,
                scenario=arguments.scenario,
                seed=arguments.seed,
                candidate_source_column=arguments.candidate_source_column,
                candidate_target_column=arguments.candidate_target_column,
            )
        elif arguments.command == "export-gt":
            value = export_gt_matrices(
                universe_path=arguments.universe,
                output_dir=arguments.output,
                cell_types=arguments.cell_types,
                scenario=arguments.scenario,
                seed=arguments.seed,
            )
        elif arguments.command == "export-prediction":
            value = export_prediction_6zt_matrix(
                universe_path=arguments.universe,
                prediction_path=arguments.prediction,
                output_dir=arguments.output,
                method_id=arguments.method_id,
                method_kind=arguments.method_kind,
                cell_type=arguments.cell_type,
                scenario=arguments.scenario,
                seed=arguments.seed,
                source_column=arguments.source_column,
                target_column=arguments.target_column,
                score_column=arguments.score_column,
                weight_column=arguments.weight_column,
                target_axis_path=arguments.target_axis,
            )
        elif arguments.command == "assemble-six-zt":
            prediction_paths: dict[int, Path] = {}
            for value_specification in arguments.prediction_zt:
                label, separator, value_path = value_specification.partition("=")
                if not separator or not label.startswith("ZT"):
                    raise Scheme2Error(
                        "--prediction-zt entries must have the form ZT0=path/to/file.csv"
                    )
                try:
                    hour = int(label[2:])
                except ValueError as error:
                    raise Scheme2Error(
                        "--prediction-zt entries must have an integer ZT hour"
                    ) from error
                if hour in prediction_paths:
                    raise Scheme2Error(f"duplicate --prediction-zt hour: ZT{hour}")
                prediction_paths[hour] = Path(value_path)
            value = assemble_six_zt_predictions(
                universe_path=arguments.universe,
                prediction_paths=prediction_paths,
                output_dir=arguments.output,
                method_id=arguments.method_id,
                cell_type=arguments.cell_type,
                scenario=arguments.scenario,
                seed=arguments.seed,
                source_column=arguments.source_column,
                target_column=arguments.target_column,
                score_column=arguments.score_column,
                weight_column=arguments.weight_column,
                target_axis_path=arguments.target_axis,
            )
        elif arguments.command == "evaluate":
            value = evaluate_scheme2(
                universe_path=arguments.universe,
                prediction_path=arguments.prediction,
                output_dir=arguments.output,
                method_id=arguments.method_id,
                method_kind=arguments.method_kind,
                cell_type=arguments.cell_type,
                scenario=arguments.scenario,
                seed=arguments.seed,
                source_column=arguments.source_column,
                target_column=arguments.target_column,
                score_column=arguments.score_column,
                weight_column=arguments.weight_column,
                target_axis_path=arguments.target_axis,
                sparsity=arguments.sparsity,
                selection_policy=arguments.selection_policy,
            )
        else:
            value = compare_scheme2_summaries(
                summary_paths=arguments.summaries,
                output_dir=arguments.output,
            )
    except (OSError, Scheme2Error, ValueError) as error:
        print(f"TECHNICAL FAIL: {error}", file=sys.stderr)
        return 2
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
