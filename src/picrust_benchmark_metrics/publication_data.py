"""Access the processed dataset used by the manuscript reproduction workflow.

The public dataset contains paired WGS-derived and inferred sample-by-KO
matrices.  This module deliberately handles only those processed matrices; it
does not download reads, run functional-inference methods, or train models.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping
import warnings

import pandas as pd


DATASET_ID = "bio-ontology-research-group/functional-inference-benchmark"
EXPECTED_STUDIES = 64
EXPECTED_SAMPLES = 2_288
EXPECTED_METHODS = ("WGS", "PICRUSt2", "Tax4Fun2", "PanFP", "MetGEMs")
MATRIX_FILENAMES: Mapping[str, str] = {
    "WGS": "wgs_reference.parquet",
    "PICRUSt2": "picrust2.parquet",
    "Tax4Fun2": "tax4fun2.parquet",
    "PanFP": "panfp.parquet",
    "MetGEMs": "metgems.parquet",
}


def resolve_dataset_root(
    dataset_root: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    dataset_id: str = DATASET_ID,
) -> Path:
    """Return a validated local dataset directory.

    Resolution order is the explicit argument, the
    ``FUNCTIONAL_INFERENCE_DATA`` environment variable, and finally a
    Hugging Face dataset snapshot download.  The environment variable is
    useful on shared systems where the processed dataset is already present.
    """

    candidate = dataset_root or os.environ.get("FUNCTIONAL_INFERENCE_DATA")
    if candidate:
        root = Path(candidate).expanduser().resolve()
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:  # pragma: no cover - exercised without optional dependency
            raise RuntimeError(
                "Install the 'manuscript' dependencies or pass --dataset-root."
            ) from exc
        root = Path(
            snapshot_download(
                repo_id=dataset_id,
                repo_type="dataset",
                cache_dir=str(cache_dir) if cache_dir else None,
            )
        ).resolve()
    validate_dataset_root(root)
    return root


def validate_dataset_root(root: str | Path) -> dict:
    """Validate the frozen matrix release and return its release metadata."""

    root = Path(root)
    required = [
        root / "release.json",
        root / "metadata" / "paired_samples.parquet",
        root / "manifests" / "study_scopes.tsv",
        root / "manifests" / "technical_strata.tsv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("dataset is missing required files: " + ", ".join(missing))
    release = json.loads((root / "release.json").read_text())
    if int(release.get("study_scopes", -1)) != EXPECTED_STUDIES:
        raise ValueError("dataset release does not contain the expected 64 study scopes")
    if int(release.get("paired_samples", -1)) != EXPECTED_SAMPLES:
        raise ValueError("dataset release does not contain the expected 2,288 paired samples")
    observed = set(release.get("methods", []))
    if observed != set(EXPECTED_METHODS):
        raise ValueError(f"unexpected dataset method set: {sorted(observed)}")
    return release


def validate_manuscript_contrast_version(
    dataset_root: str | Path,
    manuscript_contrasts: pd.DataFrame,
    *,
    strict: bool = False,
) -> None:
    """Check whether the dataset snapshot and manuscript select the same contrasts.

    Release ``1.0.0-rc2`` contains all matrices and sample IDs required by the
    manuscript, but its descriptive manifest predates the addition of the Sun
    Human TY contrast.  The manuscript manifest bundled with this repository is
    therefore authoritative for analysis.  ``strict=True`` turns this known
    release-version mismatch into an error for release audits.
    """

    path = Path(dataset_root) / "manifests" / "biological_contrasts.tsv"
    if not path.is_file():
        message = "dataset snapshot has no biological-contrast manifest"
    else:
        dataset = pd.read_csv(path, sep="\t", dtype=str)
        expected = set(manuscript_contrasts["contrast_id"].astype(str))
        observed = set(dataset["contrast_id"].astype(str))
        if observed == expected:
            return
        message = (
            "dataset contrast manifest and manuscript manifest differ: "
            f"dataset={len(observed)}, manuscript={len(expected)}, "
            f"missing_from_dataset={sorted(expected - observed)}"
        )
    if strict:
        raise ValueError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def _read_matrix(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if "sample_id" not in frame:
        raise ValueError(f"{path} has no sample_id column")
    frame = frame.set_index("sample_id")
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    if frame.index.duplicated().any() or frame.columns.duplicated().any():
        raise ValueError(f"{path} contains duplicate identifiers")
    return frame.astype(float)


def load_study_matrices(dataset_root: str | Path) -> dict[str, dict[str, pd.DataFrame]]:
    """Load the five processed matrices for every study scope."""

    root = Path(dataset_root)
    validate_dataset_root(root)
    studies: dict[str, dict[str, pd.DataFrame]] = {}
    for directory in sorted((root / "data").iterdir()):
        if not directory.is_dir():
            continue
        matrices = {
            method: _read_matrix(directory / filename)
            for method, filename in MATRIX_FILENAMES.items()
        }
        reference_samples = list(matrices["WGS"].index)
        for method, frame in matrices.items():
            if list(frame.index) != reference_samples:
                raise ValueError(f"{directory.name}/{method}: sample order differs from WGS")
        studies[directory.name] = matrices
    if len(studies) != EXPECTED_STUDIES:
        raise ValueError(f"expected 64 study directories, found {len(studies)}")
    if sum(len(block["WGS"]) for block in studies.values()) != EXPECTED_SAMPLES:
        raise ValueError("loaded study matrices do not contain 2,288 samples")
    return studies


def load_publication_population(dataset_root: str | Path):
    """Return technical-stratum matrices, study matrices, registry, and metadata.

    The first mapping provides aliases for technical strata used by contrasts
    (for example ``sun_human_ty_exact84``).  The second mapping contains one
    entry for each of the 64 study scopes used for profile-level analyses.
    """

    root = Path(dataset_root)
    studies = load_study_matrices(root)
    samples = pd.read_parquet(root / "metadata" / "paired_samples.parquet")
    samples = samples.copy()
    samples["paired_sample_id"] = samples["paired_sample_id"].astype(str)
    samples["sample_id"] = samples["paired_sample_id"]
    samples["study_id"] = samples["study_id"].astype(str)
    samples["technical_stratum_id"] = samples["technical_stratum_id"].astype(str)
    samples["stratum_id"] = samples["technical_stratum_id"]
    registry = pd.read_csv(root / "manifests" / "study_scopes.tsv", sep="\t", dtype=str)

    cache: dict[str, dict[str, pd.DataFrame]] = dict(studies)
    for stratum_id, block in samples.groupby("technical_stratum_id", sort=False):
        study_ids = block["study_id"].unique()
        if len(study_ids) != 1:
            raise ValueError(f"technical stratum {stratum_id!r} spans multiple studies")
        study_id = str(study_ids[0])
        selected = block["paired_sample_id"].tolist()
        matrices = studies[study_id]
        missing = sorted(set(selected) - set(matrices["WGS"].index))
        if missing:
            raise ValueError(f"{stratum_id}: {len(missing)} metadata samples are absent from matrices")
        cache[str(stratum_id)] = {
            method: frame.loc[selected].copy() for method, frame in matrices.items()
        }
    return cache, studies, registry, samples
