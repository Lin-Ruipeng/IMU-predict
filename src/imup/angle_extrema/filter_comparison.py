from __future__ import annotations

import csv
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from imup.angle_extrema.comparison import (
    _AXES,
    _NAME,
    ComparisonDiagnostic,
    ComparisonRunResult,
    FloatArray,
    _align_comparator,
    _analysis_sources,
    _anchor_relative_absolute_errors,
    _clean_float,
    _cutoff_slug,
    _display_path,
    _empirical_quantiles,
    _publish,
    _read_angle_data,
    _read_shifts,
    _require_shared_time_axis,
    _resolve_path,
    _source_output_dir,
    _variant_label,
    _write_json,
    load_comparison_config,
)
from imup.angle_extrema.core import AngleExtremaError, read_json_object
from imup.angle_extrema.filtering import (
    DEFAULT_FILTER_FAMILY,
    filter_input,
    read_filter_family,
    read_filter_raw_gyro,
)
from imup.preprocessing import find_repository_root

_TARGET = "lowpass_11hz"
_METHODS = ("butterworth", "elliptic")
_PERCENTILES = (50, 90, 95, 99)
_NAMES = ("comparison_name", "butterworth_comparison_name", "elliptic_comparison_name")


@dataclass(frozen=True)
class FilterComparisonConfig:
    comparison_name: str
    butterworth_comparison_name: str
    elliptic_comparison_name: str
    force: bool = False


@dataclass(frozen=True)
class _Method:
    run_dir: Path
    filter_input: str
    sources: dict[str, Path]
    variants: tuple[str, ...]
    shifts: dict[tuple[str, str], float]


def load_filter_comparison_config(
    config_path: Path, *, repository_root: Path | None = None
) -> FilterComparisonConfig:
    root = (repository_root or find_repository_root()).resolve()
    path = _resolve_path(config_path, root)
    values = read_json_object(path, "filter comparison JSON")
    unknown = set(values).difference((*_NAMES, "force"))
    if unknown:
        raise AngleExtremaError(
            f"unknown filter comparison JSON keys: {', '.join(sorted(unknown))}",
            path=path,
        )
    return _validate_config(values, path=path)


def _validate_config(
    values: Mapping[str, object], *, path: Path | None = None
) -> FilterComparisonConfig:
    names = []
    for key in _NAMES:
        value = values.get(key)
        if not isinstance(value, str) or not _NAME.fullmatch(value):
            raise AngleExtremaError(f"{key} must be a valid run name", path=path)
        names.append(value)
    force = values.get("force", False)
    if not isinstance(force, bool):
        raise AngleExtremaError("force must be a boolean", path=path)
    comparison_name, butterworth_name, elliptic_name = names
    return FilterComparisonConfig(
        comparison_name, butterworth_name, elliptic_name, force
    )


def run_filter_comparison(
    config: FilterComparisonConfig, *, repository_root: Path | None = None
) -> ComparisonRunResult:
    """Compare cutoff sensitivity on the paired time support of both methods."""
    _validate_config(asdict(config))
    root = (repository_root or find_repository_root()).resolve()
    base = root / "outputs" / "angle_extrema"
    output = base / "filter_comparisons" / config.comparison_name
    if output.exists() and not config.force:
        raise AngleExtremaError(
            "filter comparison already exists; rerun with force=true to replace it",
            path=output,
        )
    butterworth = _load_method(
        root, base, config.butterworth_comparison_name, "butterworth"
    )
    elliptic = _load_method(root, base, config.elliptic_comparison_name, "elliptic")
    if butterworth.sources != elliptic.sources:
        raise AngleExtremaError(
            "the two comparisons must use the same source files", path=base
        )
    variants = butterworth.variants
    if set(variants) != set(elliptic.variants):
        raise AngleExtremaError(
            "the two comparisons must use the same cutoff variants and raw setting",
            path=base,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    failures: list[ComparisonDiagnostic] = []
    source_quantiles: list[dict[str, str | float | int]] = []
    pooled_quantiles: list[dict[str, str | float | int]] = []
    paired_intervals: list[dict[str, str | float | int]] = []
    pooled: dict[str, list[tuple[FloatArray, FloatArray]]] = {
        variant: [] for variant in variants
    }
    processed_sources = 0
    try:
        _write_json(temporary / "filter_comparison_config.json", asdict(config))
        for source_file, source in butterworth.sources.items():
            method_dirs = tuple(
                _source_output_dir(source, method.run_dir, root) / "filtered"
                for method in (butterworth, elliptic)
            )
            try:
                targets = _load_pair(
                    method_dirs[0] / f"{_TARGET}.csv",
                    method_dirs[1] / f"{_TARGET}.csv",
                )
            except (AngleExtremaError, ValueError) as error:
                failures.append(
                    ComparisonDiagnostic(
                        getattr(error, "path", None) or source, str(error)
                    )
                )
                continue
            comparisons_before = len(paired_intervals)
            for variant in variants:
                try:
                    if variant == "raw":
                        raw = _read_angle_data(source)
                        comparators = raw.rows, raw.rows
                    else:
                        comparators = _load_pair(
                            method_dirs[0] / f"{variant}.csv",
                            method_dirs[1] / f"{variant}.csv",
                        )
                    if not np.array_equal(targets[0][:, 3], comparators[0][:, 3]):
                        raise AngleExtremaError(
                            "comparator and reference time axes differ"
                        )
                    key = source_file, variant
                    delays = butterworth.shifts[key], elliptic.shifts[key]
                    elapsed, left, right = _paired_errors(targets, comparators, delays)
                except (AngleExtremaError, ValueError) as error:
                    failures.append(
                        ComparisonDiagnostic(
                            getattr(error, "path", None) or source,
                            f"{variant}: {error}",
                        )
                    )
                    continue

                pooled[variant].append((left, right))
                source_quantiles.extend(
                    {"source_file": source_file, **row}
                    for row in _quantile_rows(variant, left, right)
                )
                paired_intervals.append(
                    {
                        "source_file": source_file,
                        "comparator": variant,
                        "sample_count": len(elapsed),
                        "start_elapsed_s": _clean_float(float(elapsed[0])),
                        "end_elapsed_s": _clean_float(float(elapsed[-1])),
                        "butterworth_shift_s": delays[0],
                        "elliptic_shift_s": delays[1],
                    }
                )
            processed_sources += int(len(paired_intervals) > comparisons_before)

        for variant, pairs in pooled.items():
            if pairs:
                left = np.concatenate([pair[0] for pair in pairs], axis=0)
                right = np.concatenate([pair[1] for pair in pairs], axis=0)
                try:
                    _plot_distribution(
                        temporary / f"{variant}_ecdf.png", variant, left, right
                    )
                except (OSError, ValueError) as error:
                    failures.append(ComparisonDiagnostic(output, f"{variant}: {error}"))
                pooled_quantiles.extend(_quantile_rows(variant, left, right))
        _write_csv(
            temporary / "paired_intervals.csv",
            (
                "source_file",
                "comparator",
                "sample_count",
                "start_elapsed_s",
                "end_elapsed_s",
                "butterworth_shift_s",
                "elliptic_shift_s",
            ),
            paired_intervals,
        )
        quantile_fields = (
            "comparator",
            "axis",
            "sample_count",
            *(
                f"{method}_p{percentile}_deg"
                for method in _METHODS
                for percentile in _PERCENTILES
            ),
        )
        _write_csv(
            temporary / "pooled_quantiles.csv", quantile_fields, pooled_quantiles
        )
        _write_csv(
            temporary / "source_quantiles.csv",
            ("source_file", *quantile_fields),
            source_quantiles,
        )
        (temporary / "README.md").write_text(
            "# Paired comparison of filter workflows\n\n"
            f"Filter inputs: Butterworth = {butterworth.filter_input}, "
            f"elliptic = {elliptic.filter_input}.\n\n"
            "Both workflows use their own 11 Hz reference and their saved shifts. "
            "For each recording and variant, the four curves are rebased at the "
            "first sample they share after delay compensation.\n\n"
            "Each ECDF pools paired time samples across recordings, separately "
            "for each axis. Recordings with more retained samples contribute more "
            "points. source_quantiles.csv reports the same quantiles per recording "
            "and axis. paired_intervals.csv records shared ranges and shifts. "
            "Raw is included as a separate comparator when enabled in both inputs.\n",
            encoding="utf-8",
        )
        _write_json(
            temporary / "filter_comparison_results.json",
            {
                "status": "failed" if failures else "succeeded",
                "processed_sources": processed_sources,
                "comparisons": len(paired_intervals),
                "filter_inputs": {
                    "butterworth": butterworth.filter_input,
                    "elliptic": elliptic.filter_input,
                },
                "failures": [
                    {
                        "path": _display_path(item.path, root) if item.path else None,
                        "message": item.message,
                    }
                    for item in failures
                ],
            },
        )
        _publish(temporary, output, force=config.force)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return ComparisonRunResult(
        output, processed_sources, len(paired_intervals), tuple(failures), ()
    )


def _load_method(root: Path, base: Path, name: str, family: str) -> _Method:
    comparison_dir = base / "comparisons" / name
    config_path = comparison_dir / "comparison_config.json"
    config = load_comparison_config(config_path, repository_root=root)
    if config.comparison_name != name or config.target_cutoff_hz != 11:
        raise AngleExtremaError(
            "expected a matching comparison name and an 11 Hz reference",
            path=config_path,
        )
    results_path = comparison_dir / "comparison_results.json"
    results = read_json_object(results_path, "comparison results")
    if results.get("status") != "succeeded":
        raise AngleExtremaError(
            "the input comparison must have succeeded", path=results_path
        )
    run_dir = base / "runs" / config.analysis_run_name
    analysis_path = run_dir / "analysis_config.json"
    analysis = read_json_object(analysis_path, "analysis configuration")
    if (
        read_filter_family(
            analysis.get("filter_family", DEFAULT_FILTER_FAMILY), path=analysis_path
        )
        != family
    ):
        raise AngleExtremaError(f"expected a {family} run", path=analysis_path)
    source_type = filter_input(
        family,
        read_filter_raw_gyro(
            analysis.get("filter_raw_gyro", False), path=analysis_path
        ),
    )
    if results.get("filter_input", source_type) != source_type:
        raise AngleExtremaError(
            "saved delays use a different filter input; rerun the source comparison",
            path=results_path,
        )
    sources = {
        _display_path(source, root): source
        for source in _analysis_sources(analysis_path, analysis, root)
    }
    variants = (
        *(("raw",) if config.include_raw else ()),
        *(
            f"lowpass_{_cutoff_slug(cutoff)}hz"
            for cutoff in config.comparison_cutoff_frequencies_hz
        ),
    )
    delay_path = comparison_dir / "delay_compensation.csv"
    records = _read_shifts(delay_path, _TARGET)
    shifts = {(row.source_file, row.comparator): row.shift_s for row in records}
    if (
        not sources
        or len(shifts) != len(records)
        or shifts.keys()
        != {(source, variant) for source in sources for variant in variants}
    ):
        raise AngleExtremaError(
            "expected one saved shift per source and comparator", path=delay_path
        )
    return _Method(run_dir, source_type, sources, variants, shifts)


def _load_pair(left_path: Path, right_path: Path) -> tuple[FloatArray, FloatArray]:
    left = _read_angle_data(left_path)
    right = _read_angle_data(right_path)
    _require_shared_time_axis(left, right, left_path, right_path)
    return left.rows, right.rows


def _paired_errors(
    targets: tuple[FloatArray, FloatArray],
    comparators: tuple[FloatArray, FloatArray],
    shifts: tuple[float, float],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    left_t, left_target, left_comparator = _align_comparator(
        targets[0], comparators[0], shifts[0]
    )
    right_t, right_target, right_comparator = _align_comparator(
        targets[1], comparators[1], shifts[1]
    )
    elapsed, left_idx, right_idx = np.intersect1d(
        left_t, right_t, assume_unique=True, return_indices=True
    )
    if elapsed.size < 2:
        raise AngleExtremaError("fewer than two common samples after both delay shifts")
    return (
        elapsed,
        _anchor_relative_absolute_errors(
            left_target[left_idx], left_comparator[left_idx]
        ),
        _anchor_relative_absolute_errors(
            right_target[right_idx], right_comparator[right_idx]
        ),
    )


def _quantile_rows(
    variant: str, left: FloatArray, right: FloatArray
) -> list[dict[str, str | float | int]]:
    return [
        {
            "comparator": variant,
            "axis": axis,
            "sample_count": len(left),
            **{
                f"{method}_p{percentile}_deg": _clean_float(float(value))
                for method, errors in zip(_METHODS, (left, right), strict=True)
                for percentile, value in zip(
                    _PERCENTILES, _empirical_quantiles(errors[:, index]), strict=True
                )
            },
        }
        for index, axis in enumerate(_AXES)
    ]


def _plot_distribution(
    path: Path, variant: str, left: FloatArray, right: FloatArray
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(11, 9), sharey=True)
    try:
        fractions = np.arange(len(left) + 1) / len(left)
        for index, ax in enumerate(axes):
            for label, color, data in (
                ("Butterworth", "#0072B2", left),
                ("Elliptic", "#D55E00", right),
            ):
                ranked = np.sort(data[:, index])
                ax.step(
                    np.r_[ranked[0], ranked],
                    fractions,
                    where="post",
                    label=label,
                    color=color,
                )
            ax.set(
                title=f"{_AXES[index].upper()} axis",
                ylabel="ECDF",
                ylim=(0, 1),
                xlim=(0, None),
            )
            ax.grid(alpha=0.3)
            ax.legend(loc="lower right")
        axes[-1].set_xlabel(
            "Absolute angle error relative to each 11 Hz reference (deg)"
        )
        figure.suptitle(f"{_variant_label(variant)} — common samples")
        figure.tight_layout()
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)


def _write_csv(
    destination: Path,
    fields: tuple[str, ...],
    rows: list[dict[str, str | float | int]],
) -> None:
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
