from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from imup.angle_extrema import (
    AnalysisConfig,
    AngleExtremaError,
    ComparisonConfig,
    FilterComparisonConfig,
    SelectConfig,
    ViolationComparisonConfig,
    load_analysis_config,
    load_comparison_config,
    load_filter_comparison_config,
    load_select_config,
    load_violation_comparison_config,
    run_angle_comparison,
    run_extrema_analysis,
    run_filter_comparison,
    run_violation_comparison,
    run_window_comparison,
    select_representative_files,
)
from imup.angle_extrema.filtering import DEFAULT_FILTER_FAMILY, FILTER_FAMILIES
from imup.preprocessing import (
    PreprocessConfig,
    PreprocessingError,
    find_repository_root,
    load_preprocess_config,
    preprocess_directory,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="imup")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_parser = subparsers.add_parser(
        "preprocess",
        help="integrate gyroscope recordings in one data directory",
    )
    source = preprocess_parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input-dir",
        type=Path,
        help="direct child directory under data/ to process",
    )
    source.add_argument(
        "--config",
        type=Path,
        help="JSON file containing input_dir and force",
    )
    preprocess_parser.add_argument(
        "--force",
        action="store_true",
        help="replace existing generated files",
    )

    extrema_parser = subparsers.add_parser(
        "extrema",
        help="select and analyze angle-extrema experiment inputs",
    )
    extrema_subparsers = extrema_parser.add_subparsers(
        dest="extrema_command",
        required=True,
    )
    select_parser = extrema_subparsers.add_parser(
        "select",
        help="select one line-count quantile file per directory",
    )
    select_parser.add_argument(
        "--config",
        type=Path,
        help="complete JSON selection configuration",
    )
    select_parser.add_argument(
        "--input-root",
        type=Path,
        help="root searched recursively for integrated-angle files",
    )
    select_parser.add_argument(
        "--quantile",
        type=float,
        default=None,
        help="nearest-rank line-count quantile to select (default: 0.5)",
    )
    select_parser.add_argument(
        "--output",
        type=Path,
        help="JSON report path",
    )
    select_parser.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="replace an existing selection report",
    )

    run_parser = extrema_subparsers.add_parser(
        "run",
        help="run an angle-extrema experiment",
    )
    run_source = run_parser.add_mutually_exclusive_group(required=True)
    run_source.add_argument(
        "--config",
        type=Path,
        help="complete JSON experiment configuration",
    )
    run_source.add_argument(
        "--input-paths",
        nargs="+",
        type=Path,
        help="integrated-angle files or direct-child directories",
    )
    run_parser.add_argument("--run-name", help="ASCII experiment identifier")
    run_parser.add_argument(
        "--window-duration-s",
        type=float,
        help="physical window duration in seconds (default: 1.0)",
    )
    run_parser.add_argument(
        "--stride-duration-s",
        type=float,
        help="physical stride duration in seconds (default: 0.5)",
    )
    run_parser.add_argument(
        "--lower-bound-deg",
        type=float,
        help="strict lower bound for window-relative angles (default: -1)",
    )
    run_parser.add_argument(
        "--upper-bound-deg",
        type=float,
        help="strict upper bound for window-relative angles (default: 1)",
    )
    run_parser.add_argument(
        "--cutoff-frequencies-hz",
        nargs="*",
        type=float,
        help="ordered causal low-pass cutoffs; pass no values for raw only",
    )
    run_parser.add_argument(
        "--filter-family",
        choices=FILTER_FAMILIES,
        help="causal low-pass filter family (default: butterworth)",
    )
    run_parser.add_argument(
        "--filter-raw-gyro",
        action="store_true",
        default=None,
        help="filter matching original gyro samples before integrating",
    )
    run_parser.add_argument(
        "--violation-plot-input-paths",
        nargs="*",
        type=Path,
        help="analyzed source files whose violating windows should be plotted",
    )
    run_parser.add_argument(
        "--save-filtered-csv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="save each causal filtered signal as CSV (default: true)",
    )
    run_parser.add_argument(
        "--allow-external-input",
        action="store_true",
        default=None,
        help="allow inputs outside outputs/preprocessing",
    )
    run_parser.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="atomically replace an existing run with the same name",
    )

    compare_parser = extrema_subparsers.add_parser(
        "compare",
        help="compare angle variants with the target integrated angle",
    )
    compare_source = compare_parser.add_mutually_exclusive_group(required=True)
    compare_source.add_argument(
        "--config",
        type=Path,
        help="complete JSON comparison configuration",
    )
    compare_source.add_argument(
        "--analysis-run-name",
        help="existing angle-extrema run to compare",
    )
    compare_parser.add_argument(
        "--comparison-name",
        help="ASCII comparison output identifier",
    )
    compare_parser.add_argument(
        "--target-cutoff-hz",
        type=float,
        help="target integrated-angle cutoff (default: 11)",
    )
    compare_parser.add_argument(
        "--comparison-cutoff-frequencies-hz",
        nargs="*",
        type=float,
        help="filtered variants compared with the target (default: 3 5 7 9)",
    )
    compare_parser.add_argument(
        "--include-raw",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="compare raw integrated angle with the target (default: true)",
    )
    compare_parser.add_argument(
        "--error-ecdf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="write anchor-relative absolute-error ECDF plots and CSVs",
    )
    compare_parser.add_argument(
        "--error-ecdf-percentile-guides",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="show p50/p90/p95/p99 horizontal guides on error ECDF plots",
    )
    compare_parser.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="atomically replace an existing comparison output",
    )

    filter_compare = extrema_subparsers.add_parser(
        "compare-filters",
        help="compare cutoff error distributions on common samples",
    )
    filter_compare_source = filter_compare.add_mutually_exclusive_group(required=True)
    filter_compare_source.add_argument("--config", type=Path)
    filter_compare_source.add_argument(
        "--comparison-name", help="paired output identifier"
    )
    filter_compare.add_argument("--butterworth-comparison-name")
    filter_compare.add_argument("--elliptic-comparison-name")
    filter_compare.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="replace an existing paired comparison with the same name",
    )

    for command, windows in (
        ("compare-violations", "target violation windows"),
        ("compare-windows", "all complete analysis windows"),
    ):
        window_parser = extrema_subparsers.add_parser(
            command, help=f"compare {windows} after estimated delay compensation"
        )
        window_source = window_parser.add_mutually_exclusive_group(required=True)
        window_source.add_argument(
            "--config",
            type=Path,
            help="complete JSON window comparison configuration",
        )
        window_source.add_argument(
            "--analysis-run-name", help="existing angle-extrema run"
        )
        window_parser.add_argument(
            "--comparison-name",
            help="existing angle comparison containing shared delay estimates",
        )
        window_parser.add_argument(
            "--force",
            action="store_true",
            default=None,
            help="atomically replace only this window comparison subtree",
        )
    return parser


def _print_diagnostic(level: str, path: Path | None, message: str) -> None:
    location = f" {path}:" if path is not None else ""
    print(f"{level}:{location} {message}", file=sys.stderr)


def _run_preprocess(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    repository_root = find_repository_root()

    config_path: Path | None = args.config
    if config_path is not None:
        if args.force:
            parser.error("--config cannot be combined with --force")
        config = load_preprocess_config(config_path, repository_root=repository_root)
    else:
        input_dir: Path | None = args.input_dir
        if input_dir is None:
            parser.error("--input-dir is required when --config is not used")
        config = PreprocessConfig(input_dir=input_dir, force=bool(args.force))

    result = preprocess_directory(config, repository_root=repository_root)

    for file_result in result.processed:
        _print_diagnostic(
            "INFO",
            file_result.source,
            (
                f"wrote {file_result.destination}; rows={file_result.output_rows}; "
                f"frequency_hz={file_result.estimated_frequency_hz:.6f}; "
                f"period_ms={file_result.sample_interval_seconds * 1_000:.6f}; "
                f"intervals_over_10pct={file_result.fraction_over_ten_percent:.6%}; "
                f"max_interval_ratio={file_result.max_interval_ratio:.6f}"
            ),
        )

    for diagnostic in result.warnings:
        _print_diagnostic("WARNING", diagnostic.path, diagnostic.message)
    for diagnostic in result.skipped:
        _print_diagnostic("WARNING", diagnostic.path, diagnostic.message)
    for diagnostic in result.failed:
        _print_diagnostic("ERROR", diagnostic.path, diagnostic.message)

    _print_diagnostic(
        "INFO",
        result.config_path,
        "saved normalized preprocessing configuration",
    )
    print(
        "SUMMARY: "
        f"processed={len(result.processed)} "
        f"ignored_accel={result.ignored_accel} "
        f"skipped={len(result.skipped)} "
        f"failed={len(result.failed)} "
        f"warnings={result.warning_count}",
        file=sys.stderr,
    )
    return result.exit_code


def _run_extrema_select(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> int:
    repository_root = find_repository_root()
    if args.config is not None:
        if any(
            value is not None
            for value in (args.input_root, args.quantile, args.output, args.force)
        ):
            parser.error("--config cannot be combined with selection overrides")
        config = load_select_config(args.config, repository_root=repository_root)
    else:
        if args.input_root is None or args.output is None:
            parser.error("--input-root and --output are required without --config")
        config = SelectConfig(
            input_root=args.input_root,
            output=args.output,
            quantile=0.5 if args.quantile is None else float(args.quantile),
            force=False if args.force is None else bool(args.force),
        )
    result = select_representative_files(
        config,
        repository_root=repository_root,
    )
    for warning in result.warnings:
        _print_diagnostic("WARNING", warning.path, warning.message)
    for detail in result.details:
        _print_diagnostic(
            "INFO",
            detail.selected_path,
            (
                f"selected quantile={detail.quantile:g}; rows={detail.row_count}; "
                f"directory_files={detail.directory_file_count}"
            ),
        )
    _print_diagnostic("INFO", result.output_path, "saved selection report")
    print(
        "SUMMARY: "
        f"directories={len(result.details)} "
        f"selected={len(result.details)} "
        f"warnings={len(result.warnings)}",
        file=sys.stderr,
    )
    return 0


def _run_extrema_analysis(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> int:
    repository_root = find_repository_root()
    config_path: Path | None = args.config
    override_names = (
        "run_name",
        "window_duration_s",
        "stride_duration_s",
        "lower_bound_deg",
        "upper_bound_deg",
        "cutoff_frequencies_hz",
        "filter_family",
        "filter_raw_gyro",
        "violation_plot_input_paths",
        "save_filtered_csv",
        "allow_external_input",
        "force",
    )
    if config_path is not None:
        if any(getattr(args, name) is not None for name in override_names):
            parser.error("--config cannot be combined with run parameter overrides")
        config = load_analysis_config(config_path, repository_root=repository_root)
    else:
        if args.run_name is None:
            parser.error("--run-name is required when --config is not used")
        config = AnalysisConfig(
            run_name=str(args.run_name),
            input_paths=tuple(args.input_paths),
            window_duration_s=(
                1.0 if args.window_duration_s is None else float(args.window_duration_s)
            ),
            stride_duration_s=(
                0.5 if args.stride_duration_s is None else float(args.stride_duration_s)
            ),
            lower_bound_deg=(
                -1.0 if args.lower_bound_deg is None else float(args.lower_bound_deg)
            ),
            upper_bound_deg=(
                1.0 if args.upper_bound_deg is None else float(args.upper_bound_deg)
            ),
            cutoff_frequencies_hz=(
                (11.0, 9.0, 7.0, 5.0, 3.0)
                if args.cutoff_frequencies_hz is None
                else tuple(args.cutoff_frequencies_hz)
            ),
            filter_family=args.filter_family or DEFAULT_FILTER_FAMILY,
            filter_raw_gyro=bool(args.filter_raw_gyro),
            violation_plot_input_paths=(
                ()
                if args.violation_plot_input_paths is None
                else tuple(args.violation_plot_input_paths)
            ),
            save_filtered_csv=(
                True if args.save_filtered_csv is None else args.save_filtered_csv
            ),
            allow_external_input=(
                False
                if args.allow_external_input is None
                else args.allow_external_input
            ),
            force=False if args.force is None else args.force,
        )

    result = run_extrema_analysis(config, repository_root=repository_root)
    for source in result.processed:
        _print_diagnostic("INFO", source, "completed angle-extrema analysis")
    for warning in result.warnings:
        _print_diagnostic("WARNING", warning.path, warning.message)
    for failure in result.failures:
        _print_diagnostic("ERROR", failure.path, failure.message)
    _print_diagnostic("INFO", result.run_dir, "published angle-extrema run")
    print(
        "SUMMARY: "
        f"processed={len(result.processed)} "
        f"failed={len(result.failures)} "
        f"warnings={len(result.warnings)}",
        file=sys.stderr,
    )
    return result.exit_code


def _run_extrema_comparison(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> int:
    repository_root = find_repository_root()
    config_path: Path | None = args.config
    override_names = (
        "analysis_run_name",
        "comparison_name",
        "target_cutoff_hz",
        "comparison_cutoff_frequencies_hz",
        "include_raw",
        "error_ecdf",
        "error_ecdf_percentile_guides",
        "force",
    )
    if config_path is not None:
        if any(getattr(args, name) is not None for name in override_names):
            parser.error("--config cannot be combined with comparison overrides")
        config = load_comparison_config(config_path, repository_root=repository_root)
    else:
        if args.analysis_run_name is None or args.comparison_name is None:
            parser.error(
                "--analysis-run-name and --comparison-name are required without --config"
            )
        config = ComparisonConfig(
            comparison_name=str(args.comparison_name),
            analysis_run_name=str(args.analysis_run_name),
            target_cutoff_hz=(
                11.0 if args.target_cutoff_hz is None else float(args.target_cutoff_hz)
            ),
            comparison_cutoff_frequencies_hz=(
                (3.0, 5.0, 7.0, 9.0)
                if args.comparison_cutoff_frequencies_hz is None
                else tuple(args.comparison_cutoff_frequencies_hz)
            ),
            include_raw=True if args.include_raw is None else bool(args.include_raw),
            error_ecdf=(False if args.error_ecdf is None else bool(args.error_ecdf)),
            error_ecdf_percentile_guides=(
                False
                if args.error_ecdf_percentile_guides is None
                else bool(args.error_ecdf_percentile_guides)
            ),
            force=False if args.force is None else bool(args.force),
        )
    result = run_angle_comparison(config, repository_root=repository_root)
    for warning in result.warnings:
        _print_diagnostic("WARNING", warning.path, warning.message)
    for failure in result.failures:
        _print_diagnostic("ERROR", failure.path, failure.message)
    _print_diagnostic("INFO", result.output_dir, "published angle comparison")
    print(
        "SUMMARY: "
        f"processed={result.processed_sources} "
        f"comparisons={result.comparisons} "
        f"failed={len(result.failures)} "
        f"warnings={len(result.warnings)}",
        file=sys.stderr,
    )
    return result.exit_code


def _run_filter_comparison(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    root = find_repository_root()
    if args.config is not None:
        if any(
            value is not None
            for value in (
                args.butterworth_comparison_name,
                args.elliptic_comparison_name,
                args.force,
            )
        ):
            parser.error("--config cannot be combined with filter comparison overrides")
        config = load_filter_comparison_config(args.config, repository_root=root)
    else:
        if (
            args.butterworth_comparison_name is None
            or args.elliptic_comparison_name is None
        ):
            parser.error(
                "--butterworth-comparison-name and --elliptic-comparison-name "
                "are required without --config"
            )
        config = FilterComparisonConfig(
            comparison_name=args.comparison_name,
            butterworth_comparison_name=args.butterworth_comparison_name,
            elliptic_comparison_name=args.elliptic_comparison_name,
            force=bool(args.force),
        )
    result = run_filter_comparison(config, repository_root=root)
    for failure in result.failures:
        _print_diagnostic("ERROR", failure.path, failure.message)
    _print_diagnostic("INFO", result.output_dir, "published paired filter comparison")
    print(
        f"SUMMARY: processed={result.processed_sources} comparisons={result.comparisons} "
        f"failed={len(result.failures)} warnings={len(result.warnings)}",
        file=sys.stderr,
    )
    return result.exit_code


def _run_window_comparison(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> int:
    repository_root = find_repository_root()
    config_path: Path | None = args.config
    override_names = ("analysis_run_name", "comparison_name", "force")
    if config_path is not None:
        if any(getattr(args, name) is not None for name in override_names):
            parser.error("--config cannot be combined with window comparison overrides")
        config = load_violation_comparison_config(
            config_path, repository_root=repository_root
        )
    else:
        if args.analysis_run_name is None or args.comparison_name is None:
            parser.error(
                "--analysis-run-name and --comparison-name are required without "
                "--config"
            )
        config = ViolationComparisonConfig(
            comparison_name=str(args.comparison_name),
            analysis_run_name=str(args.analysis_run_name),
            force=False if args.force is None else bool(args.force),
        )
    if args.extrema_command == "compare-windows":
        result = run_window_comparison(config, repository_root=repository_root)
        message = "published complete window comparisons"
    else:
        result = run_violation_comparison(config, repository_root=repository_root)
        message = "published target violation comparisons"
    for warning in result.warnings:
        _print_diagnostic("WARNING", warning.path, warning.message)
    for failure in result.failures:
        _print_diagnostic("ERROR", failure.path, failure.message)
    _print_diagnostic("INFO", result.output_dir, message)
    print(
        "SUMMARY: "
        f"processed={result.processed_sources} "
        f"target_windows={result.target_windows} "
        f"plots={result.plots} "
        f"failed={len(result.failures)} "
        f"warnings={len(result.warnings)}",
        file=sys.stderr,
    )
    return result.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "preprocess":
            return _run_preprocess(args, parser)
        if args.command == "extrema" and args.extrema_command == "select":
            return _run_extrema_select(args, parser)
        if args.command == "extrema" and args.extrema_command == "run":
            return _run_extrema_analysis(args, parser)
        if args.command == "extrema" and args.extrema_command == "compare":
            return _run_extrema_comparison(args, parser)
        if args.command == "extrema" and args.extrema_command == "compare-filters":
            return _run_filter_comparison(args, parser)
        if args.command == "extrema" and args.extrema_command in (
            "compare-violations",
            "compare-windows",
        ):
            return _run_window_comparison(args, parser)
    except (PreprocessingError, AngleExtremaError) as error:
        _print_diagnostic("ERROR", error.path, str(error))
        return 2

    parser.error(f"unsupported command: {args.command}")
