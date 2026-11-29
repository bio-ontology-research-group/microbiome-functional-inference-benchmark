from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from picrust_benchmark_metrics.effect_extensions import (
    ko_level_error,
    weighted_calibration_components,
)
from picrust_benchmark_metrics.manuscript_helpers import contrast_definitions
from picrust_benchmark_metrics.publication_data import (
    EXPECTED_METHODS,
    resolve_dataset_root,
    validate_dataset_root,
    validate_manuscript_contrast_version,
)


REPOSITORY = Path(__file__).resolve().parents[1]
CONTRASTS = REPOSITORY / "manuscript" / "manifests" / "biological_contrasts.tsv"
MEMBERSHIP = REPOSITORY / "manuscript" / "manifests" / "contrast_sample_membership.tsv.gz"


def _minimal_release(root: Path, *, contrast_ids: list[str] | None = None) -> Path:
    (root / "metadata").mkdir(parents=True)
    (root / "manifests").mkdir()
    (root / "release.json").write_text(
        json.dumps(
            {
                "study_scopes": 64,
                "paired_samples": 2288,
                "methods": list(EXPECTED_METHODS),
            }
        )
    )
    pd.DataFrame({"paired_sample_id": []}).to_parquet(root / "metadata" / "paired_samples.parquet")
    pd.DataFrame({"study_id": []}).to_csv(root / "manifests" / "study_scopes.tsv", sep="\t", index=False)
    pd.DataFrame({"technical_stratum_id": []}).to_csv(
        root / "manifests" / "technical_strata.tsv", sep="\t", index=False
    )
    if contrast_ids is not None:
        pd.DataFrame({"contrast_id": contrast_ids}).to_csv(
            root / "manifests" / "biological_contrasts.tsv", sep="\t", index=False
        )
    return root


def test_release_validation_and_explicit_resolution(tmp_path):
    root = _minimal_release(tmp_path / "release")
    metadata = validate_dataset_root(root)
    assert metadata["study_scopes"] == 64
    assert resolve_dataset_root(root) == root.resolve()


def test_manifest_version_mismatch_warns_or_fails(tmp_path):
    manuscript = pd.DataFrame({"contrast_id": ["one", "two"]})
    root = _minimal_release(tmp_path / "release", contrast_ids=["one"])
    with pytest.warns(RuntimeWarning, match="manuscript manifest differ"):
        validate_manuscript_contrast_version(root, manuscript)
    with pytest.raises(ValueError, match="missing_from_dataset"):
        validate_manuscript_contrast_version(root, manuscript, strict=True)


def test_current_manifest_has_fourteen_complete_contrasts():
    table = pd.read_csv(CONTRASTS, sep="\t", dtype=str)
    definitions = contrast_definitions(CONTRASTS, MEMBERSHIP)
    assert len(table) == 14
    assert len(definitions) == 14
    assert {item["design"] for item in definitions} == {"unpaired", "paired"}
    assert all("labels" in item or "pairs" in item for item in definitions)


def test_weighted_slope_decomposition_and_ko_error():
    predicted = np.array([-0.5, 0.0, 0.5])
    observed = np.array([-0.25, 0.0, 0.25])
    weights = np.array([2.0, 1.0, 2.0])
    fit = weighted_calibration_components(predicted, observed, weights)
    assert fit.slope == pytest.approx(0.5)
    assert fit.pearson_r == pytest.approx(1.0)
    assert fit.observed_to_predicted_sd_ratio == pytest.approx(0.5)
    assert fit.slope == pytest.approx(fit.pearson_r * fit.observed_to_predicted_sd_ratio)
    error = ko_level_error(observed, predicted)
    assert error["ko_effect_mae"] == pytest.approx(1 / 6)


@pytest.mark.skipif(
    not os.environ.get("FUNCTIONAL_INFERENCE_DATA"),
    reason="set FUNCTIONAL_INFERENCE_DATA to run the 64-study release integration check",
)
def test_local_release_contains_every_manuscript_sample():
    from picrust_benchmark_metrics.publication_data import load_publication_population

    root = resolve_dataset_root(os.environ["FUNCTIONAL_INFERENCE_DATA"])
    cache, studies, _, _ = load_publication_population(root)
    assert len(studies) == 64
    for contrast in contrast_definitions(CONTRASTS, MEMBERSHIP):
        available = set(cache[contrast["stratum_id"]]["WGS"].index)
        if contrast["design"] == "unpaired":
            selected = set(contrast["labels"].index)
        else:
            selected = {
                sample
                for row in contrast["pairs"].itertuples()
                for sample in row.sample_a + row.sample_b
            }
        assert selected <= available
