from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from imup import main


def _write_comparison(
    repository: Path, family: str, ref_slope: float, shift: float
) -> None:
    elapsed = np.arange(6.0)
    scales = np.array([1, 2, -1])
    relative = Path("outputs/preprocessing/session/sampleintegrated_angle.csv")
    source = repository / relative
    source.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(source, np.c_[elapsed[:, None] ** 2 * scales, elapsed], delimiter=",")
    base = repository / "outputs/angle_extrema"
    run = base / "runs" / family
    filtered = run / "sources/session/sampleintegrated_angle/filtered"
    filtered.mkdir(parents=True)
    np.savetxt(
        filtered / "lowpass_11hz.csv",
        np.c_[ref_slope * elapsed[:, None] * scales, elapsed],
        delimiter=",",
    )
    (run / "analysis_config.json").write_text(
        json.dumps({"input_paths": [str(relative)], "filter_family": family}),
        encoding="utf-8",
    )
    comparison = base / "comparisons" / family
    comparison.mkdir(parents=True)
    (comparison / "comparison_config.json").write_text(
        json.dumps(
            {
                "comparison_name": family,
                "analysis_run_name": family,
                "comparison_cutoff_frequencies_hz": [],
            }
        ),
        encoding="utf-8",
    )
    (comparison / "comparison_results.json").write_text(
        '{"status": "succeeded"}', encoding="utf-8"
    )
    action = "advance" if shift < 0 else "delay"
    (comparison / "delay_compensation.csv").write_text(
        "source_file,comparator,target,estimated_shift_s,estimated_shift_ms,"
        "shift_action,correlation\n"
        f"{relative},raw,lowpass_11hz,{shift},{shift * 1000},{action},1\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("use_json", [False, True])
def test_compare_filters_rebases_both_workflows_on_the_same_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_json: bool,
) -> None:
    (tmp_path / "src/imup").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    _write_comparison(tmp_path, "butterworth", ref_slope=1, shift=1)
    _write_comparison(tmp_path, "elliptic", ref_slope=2, shift=-1)
    monkeypatch.chdir(tmp_path)
    request = {
        "comparison_name": "paired",
        "butterworth_comparison_name": "butterworth",
        "elliptic_comparison_name": "elliptic",
        "force": False,
    }
    if use_json:
        (tmp_path / "request.json").write_text(json.dumps(request), encoding="utf-8")
        args = ["--config", "request.json"]
    else:
        args = [
            "--comparison-name",
            "paired",
            "--butterworth-comparison-name",
            "butterworth",
            "--elliptic-comparison-name",
            "elliptic",
        ]

    assert main(["extrema", "compare-filters", *args]) == 0

    output = tmp_path / "outputs/angle_extrema/filter_comparisons/paired"
    with (output / "paired_intervals.csv").open(newline="") as stream:
        [support] = list(csv.DictReader(stream))
    assert float(support["start_elapsed_s"]) == 1
    assert float(support["end_elapsed_s"]) == 4
    assert int(support["sample_count"]) == 4
    with (output / "pooled_quantiles.csv").open(newline="") as stream:
        [x, y, z] = list(csv.DictReader(stream))
    assert [row["axis"] for row in (x, y, z)] == ["x", "y", "z"]
    # Common-support X errors are [0, 0, 2, 6] and [0, 3, 8, 15].
    assert float(x["butterworth_p50_deg"]) == 0
    assert float(x["elliptic_p50_deg"]) == 3
    assert float(x["butterworth_p95_deg"]) == 6
    assert float(x["elliptic_p95_deg"]) == 15
    assert float(y["elliptic_p95_deg"]) == 30
    assert float(z["elliptic_p95_deg"]) == 15
    assert (output / "raw_ecdf.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads((output / "filter_comparison_config.json").read_text()) == request
