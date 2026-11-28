"""Eye layouts and the fixed transforms that feed receptor responses to the connectome."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from fly_brain.connectome import (
    ReceptorInputMap,
)
from fly_brain.contracts import Eye, SensorLayout
from fly_brain.datasets import (
    CachedStillDataset,
)
from fly_brain.eye import fly_lattice
from fly_brain.models import (
    ConnectomeBatch,
    ConnectomeInputTransform,
    ConnectomeModelConfig,
    ReceptorPoolingInputTransform,
    SpatialBatch,
    SpatialModelConfig,
    SpatialTrainingConfig,
)
from fly_brain.models.connectome import DirectReceptorInputTransform
from fly_vision.config import FlyVisionConfig, config_hash
from fly_vision.lattice import Lattice, lattice_hash
from fly_vision.projection import to_unit


def input_map_sha256(input_map: ReceptorInputMap) -> str:
    """Hash the receptor-to-port assignment, independent of the rest of the graph."""
    manifest = {
        key: value for key, value in input_map.to_manifest().items() if key != "graph_sha256"
    }
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    return hashlib.sha256(payload.encode()).hexdigest()


def default_sensor_layout() -> SensorLayout:
    """The eye layout of the fly lattice (``fly_brain.eye``: fly-vision's, with this fly's
    pale/yellow map) and fly-vision's sensor config (audit 14, endgame E1c).

    It is the layout a stills cache built with them records, without needing one."""
    return layout_of(fly_lattice())


def layout_of(lattice: Lattice) -> SensorLayout:
    """The sensor layout of ``lattice`` with fly-vision's default sensor config."""
    layout_id = f"{lattice.version}:{lattice_hash(lattice)}:{config_hash(FlyVisionConfig())}"
    return SensorLayout(
        layout_id,
        lattice.ommatidium_id.astype(np.int64),
        tuple(Eye.LEFT if value == "L" else Eye.RIGHT for value in lattice.eye),
        to_unit(lattice.direction_deg[:, 0], lattice.direction_deg[:, 1]).astype(np.float32),
        tuple(str(value) for value in lattice.subtype),
        ("R1_6", "R7", "R8"),
        "fly-vision-cache-v1",
        layout_id,
        config_hash(FlyVisionConfig()),
    )


def sensor_layout(layout_cache: Path | None) -> SensorLayout:
    """The default layout; a given stills cache (the old ``--layout-cache``) must match it."""
    layout = default_sensor_layout()
    if layout_cache is None:
        return layout
    cached = cached_sensor_layout([CachedStillDataset.load(layout_cache)])
    if cached.layout_id != layout.layout_id or not np.allclose(
        cached.directions, layout.directions, atol=1e-5
    ):
        raise ValueError(
            f"the layout of {layout_cache} ({cached.layout_id}) is not the default fly-vision "
            f"layout ({layout.layout_id}); leave out --layout-cache"
        )
    return layout


def cached_sensor_layout(datasets: list[CachedStillDataset]) -> SensorLayout:
    if not datasets:
        raise ValueError("at least one cached dataset is required")
    first = datasets[0]
    lattice = fly_lattice()
    if first.activations.shape[1] != lattice.ommatidium_id.size:
        raise ValueError("cached sensor sites do not match the default fly-vision lattice")
    return SensorLayout(
        str(first.metadata["layout_id"]),
        lattice.ommatidium_id.astype(np.int64),
        tuple(Eye.LEFT if value == "L" else Eye.RIGHT for value in lattice.eye),
        first.directions,
        tuple(str(value) for value in lattice.subtype),
        ("R1_6", "R7", "R8"),
        "fly-vision-cache-v1",
        str(first.metadata["layout_id"]),
        str(first.metadata["sensor_config_hash"]),
    )


def connectome_batch(
    datasets: list[CachedStillDataset],
    split: str,
    input_map: ReceptorInputMap,
    frontend: ConnectomeInputTransform | None = None,
) -> ConnectomeBatch:
    spatial = spatial_batch(datasets, split)
    weighted = spatial.coverage @ spatial.directions
    norms = np.linalg.norm(weighted, axis=1)
    direction = np.zeros_like(weighted, dtype=np.float32)
    nonzero = norms > 0
    direction[nonzero] = weighted[nonzero] / norms[nonzero, None]
    return ConnectomeBatch(
        (
            input_map.transform(spatial.signals, valid=spatial.valid)
            if frontend is None
            else frontend.transform(spatial)
        ),
        spatial.presence,
        direction,
    )


#: The ``sensory_features.frontend.kind`` each ``input_transform`` writes into a port cache.
FRONTEND_KINDS = {
    "receptor": "direct_receptor",
    "receptor_contrast": "contrast_receptor",
    "per_eye_mean": "per_eye_mean",
    "regional_mean": "regional_mean",
}


def check_cache_frontend(config: ConnectomeModelConfig, manifest: Mapping[str, Any]) -> None:
    """Refuse a port cache built through another input transform than ``config``'s (audit 3).

    The receptor input map does not depend on the transform, so its hash alone would let an
    old cache built through the removed spatial-coverage frontend (``frozen_spatial_coverage``)
    train a receptor model."""
    raw = manifest.get("frontend")
    if not isinstance(raw, dict):
        raise ValueError("the port cache does not record its frontend; rebuild it")
    frontend = cast(dict[str, Any], raw)
    expected = FRONTEND_KINDS.get(config.input_transform, config.input_transform)
    if frontend.get("kind") != expected:
        raise ValueError(
            f"the config's input_transform {config.input_transform!r} needs a cache built "
            f"through {expected!r}, but this one was built through {frontend.get('kind')!r}"
        )


def connectome_frontend(
    config: ConnectomeModelConfig, layout: SensorLayout, input_map: ReceptorInputMap
) -> tuple[ConnectomeInputTransform, dict[str, object]]:
    """The fixed transform from receptor responses to the connectome's photoreceptor ports:
    raw receptors, their contrast, or a pooled control. No learned frontend exists any more;
    the frozen spatial-coverage heatmap handed the brain the answer (the 2026-11-25 reset)."""
    if config.input_transform in {"receptor", "receptor_contrast"}:
        contrast = config.input_transform == "receptor_contrast"
        direct = DirectReceptorInputTransform(
            input_map, contrast=contrast, eyes=layout.eyes if contrast else None
        )
        return direct, {
            "kind": FRONTEND_KINDS[config.input_transform],
            "biological_status": direct.biological_status.value,
            "frozen_parameter_count": 0,
        }
    transform = ReceptorPoolingInputTransform(
        cast(Literal["per_eye_mean", "regional_mean"], config.input_transform),
        layout.eyes,
        input_map,
        config.regional_azimuth_bins,
        config.regional_elevation_bins,
    )
    return transform, {
        "kind": config.input_transform,
        "biological_status": transform.biological_status.value,
        "azimuth_bins": config.regional_azimuth_bins,
        "elevation_bins": config.regional_elevation_bins,
        "frozen_parameter_count": 0,
    }


def load_spatial_config(path: Path) -> tuple[SpatialModelConfig, SpatialTrainingConfig]:
    raw_values: Any = json.loads(path.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("spatial experiment config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.get("format") != "fly-brain-spatial-experiment-v1":
        raise ValueError("unsupported spatial experiment config format")
    model_values = values.get("model")
    training_values = values.get("training")
    if not isinstance(model_values, dict) or not isinstance(training_values, dict):
        raise ValueError("spatial experiment config requires model and training objects")
    try:
        return SpatialModelConfig(**cast(dict[str, Any], model_values)), SpatialTrainingConfig(
            **cast(dict[str, Any], training_values)
        )
    except TypeError as error:
        raise ValueError(f"invalid spatial experiment setting: {error}") from error


def spatial_batch(datasets: list[CachedStillDataset], split: str) -> SpatialBatch:
    if not datasets:
        raise ValueError("at least one cached dataset is required")
    first = datasets[0]
    if any(
        not np.array_equal(dataset.valid, first.valid)
        or not np.allclose(dataset.directions, first.directions)
        or dataset.activations.shape[1:] != first.activations.shape[1:]
        for dataset in datasets[1:]
    ):
        raise ValueError("spatial datasets must use the same sensor layout")
    selected = [np.asarray(dataset.splits) == split for dataset in datasets]
    if any(not mask.any() for mask in selected):
        raise ValueError(f"every spatial dataset must contain {split!r} samples")
    return SpatialBatch(
        signals=np.concatenate(
            [dataset.activations[mask] for dataset, mask in zip(datasets, selected, strict=True)]
        ),
        valid=first.valid,
        coverage=np.concatenate(
            [dataset.coverage[mask] for dataset, mask in zip(datasets, selected, strict=True)]
        ),
        directions=first.directions,
    )
