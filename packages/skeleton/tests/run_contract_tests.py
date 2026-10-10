"""Dependency-light runner for the fixed contract tests (pytest remains optional)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import test_core_contract as tests


def main() -> None:
    tests.test_tf_peak_formula_uses_binary_accessibility_and_removes_self_loop()
    tests.test_percentile_and_topk_are_deterministic_on_ties()
    tests.test_remove_self_loops_uses_names_not_axis_positions()
    with tempfile.TemporaryDirectory() as directory:
        tests.test_custom_tf_gene_provider_reorders_axes_and_keeps_tf_subset(Path(directory))
    with tempfile.TemporaryDirectory() as directory:
        tests.test_meme_filter_supports_inferred_and_explicit_mapping(Path(directory))
    with tempfile.TemporaryDirectory() as directory:
        tests.test_registered_cohort_can_use_explicit_prefix_semantics(Path(directory))
    print("6 contract tests passed")


if __name__ == "__main__":
    main()
