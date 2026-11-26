"""Commands on still datasets: prepare, audit and the still-frame models."""

import argparse
import hashlib
import json
import resource
import time
from dataclasses import asdict, replace
from typing import Any, cast

import jax
import numpy as np

from fly_brain.cli.build import build_connectome, load_connectome_config
from fly_brain.cli.common import git_revision
from fly_brain.cli.evaluation import (
    connectome_targets,
    evaluate_connectome,
    evaluate_mlp,
    evaluate_spatial,
    select_presence_threshold,
    spatial_targets,
    still_targets,
)
from fly_brain.cli.inputs import (
    cached_sensor_layout,
    connectome_batch,
    connectome_frontend,
    load_spatial_config,
    spatial_batch,
)
from fly_brain.datasets import (
    CachedStillDataset,
    StillLabelAuditConfig,
    audit_still_labels,
    combine_batches,
    convert_honey_factory_dataset,
    load_image_localization_batches,
)
from fly_brain.experiments import save_checkpoint
from fly_brain.models import (
    CNNLocalizationModel,
    ConnectomeLocalizationModel,
    LinearLocalizationModel,
    MLPLocalizationModel,
    SpatialLocalizationModel,
    SpatialTrainingConfig,
    build_angular_topology,
    train_cnn,
    train_connectome,
    train_linear,
    train_mlp,
    train_spatial,
)
from fly_brain.tasks import evaluate_localization
from fly_vision.lattice import default_lattice


def prepare_stills_command(args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        manifest = json.loads((dataset / "dataset.json").read_text())
        output = args.out / f"{manifest['dataset_id']}.fly-brain.npz"
        print(f"preparing {manifest['dataset_id']} -> {output}", flush=True)

        def progress(done: int, total: int) -> None:
            if done == total or done % 50 == 0:
                print(f"  {done}/{total}", flush=True)

        converted = convert_honey_factory_dataset(
            dataset,
            output,
            matrix_cache=args.matrix_cache,
            workers=args.workers,
            progress=progress,
        )
        print(f"  wrote {converted.rows} samples", flush=True)
    return 0


def audit_stills_command(args: argparse.Namespace) -> int:
    raw_values: Any = json.loads(args.config.read_text())
    if not isinstance(raw_values, dict):
        raise ValueError("still-label audit config must be a JSON object")
    values = cast(dict[str, Any], raw_values)
    if values.pop("format", None) != ("fly-brain-still-label-audit-config-v1"):
        raise ValueError("unsupported still-label audit config format")
    try:
        config = StillLabelAuditConfig(**values)
    except TypeError as error:
        raise ValueError(f"invalid still-label audit setting: {error}") from error
    report = audit_still_labels(
        args.dataset,
        CachedStillDataset.load(args.cache),
        matrix_cache=args.matrix_cache,
        config=config,
    )
    payload = report.as_dict()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 1


def train_linear_command(args: argparse.Namespace) -> int:
    datasets = [CachedStillDataset.load(path) for path in args.caches]
    train = combine_batches([dataset.batch("train") for dataset in datasets])
    validation = combine_batches([dataset.batch("validation") for dataset in datasets])
    test = combine_batches([dataset.batch("test") for dataset in datasets])
    model = LinearLocalizationModel(train.input_width, train.site_count, predict_coverage=False)
    result = train_linear(
        model,
        train,
        steps=args.steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    report = {
        "format": "fly-brain-linear-report-v1",
        "datasets": [dataset.metadata for dataset in datasets],
        "model": {
            "kind": "linear_localisation",
            "input_width": model.input_width,
            "site_count": model.site_count,
            "predict_coverage": model.predict_coverage,
        },
        "training": {
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "samples": train.features.shape[0],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, validation.features),
                still_targets(validation),
            )
        ),
        "test": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, test.features), still_targets(test)
            )
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def train_mlp_command(args: argparse.Namespace) -> int:
    datasets = [CachedStillDataset.load(path) for path in args.caches]
    train = combine_batches([dataset.batch("train") for dataset in datasets])
    validation = combine_batches([dataset.batch("validation") for dataset in datasets])
    test = combine_batches([dataset.batch("test") for dataset in datasets])
    model = MLPLocalizationModel(train.input_width, hidden_width=args.hidden_width)
    result = train_mlp(
        model,
        train,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    report = {
        "format": "fly-brain-mlp-report-v1",
        "git_revision": git_revision(),
        "datasets": [dataset.metadata for dataset in datasets],
        "model": {
            "kind": "mlp_localisation",
            "input_width": model.input_width,
            "hidden_width": model.hidden_width,
            "hidden_layers": 2,
        },
        "training": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "samples": train.features.shape[0],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
        },
        "validation": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, validation.features),
                still_targets(validation),
            )
        ),
        "test": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, test.features), still_targets(test)
            )
        ),
        "per_dataset": {
            str(dataset.metadata["source_dataset_id"]): {
                split: evaluate_mlp(model, result.parameters, dataset.batch(split))
                for split in ("validation", "test")
            }
            for dataset in datasets
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def train_image_mlp_command(args: argparse.Namespace) -> int:
    values = cast(dict[str, Any], json.loads(args.config.read_text()))
    if values.pop("format", None) != "fly-brain-image-mlp-experiment-v1":
        raise ValueError("unsupported image MLP experiment config format")
    downsample_factor = int(values.pop("downsample_factor"))
    workers = int(values.pop("workers"))
    hidden_width = int(values.pop("hidden_width"))
    steps = int(values.pop("steps"))
    batch_size = int(values.pop("batch_size"))
    learning_rate = float(values.pop("learning_rate"))
    seed = int(values.pop("seed"))
    if values:
        raise ValueError(f"unknown image MLP settings: {sorted(values)}")
    labels = CachedStillDataset.load(args.labels)
    batches = load_image_localization_batches(
        args.dataset,
        labels,
        downsample_factor=downsample_factor,
        workers=workers,
    )
    train, validation, test = (batches[name] for name in ("train", "validation", "test"))
    model = MLPLocalizationModel(train.input_width, hidden_width=hidden_width)
    result = train_mlp(
        model,
        train,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
    )
    validation_prediction = model.predict_features(result.parameters, validation.features)
    threshold_config = SpatialTrainingConfig()
    threshold = select_presence_threshold(
        validation_prediction.presence_probability,
        validation.presence.astype(np.bool_),
        threshold_config,
    )
    report: dict[str, object] = {
        "format": "fly-brain-image-mlp-report-v1",
        "git_revision": git_revision(),
        "dataset": labels.metadata,
        "model": {
            "kind": "raw_image_mlp",
            "input_width": model.input_width,
            "hidden_width": hidden_width,
            "downsample_factor": downsample_factor,
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "samples": train.features.shape[0],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "selected_presence_threshold": threshold,
        },
        "validation": asdict(
            evaluate_localization(
                validation_prediction, still_targets(validation), presence_threshold=threshold
            )
        ),
        "test": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, test.features),
                still_targets(test),
                presence_threshold=threshold,
            )
        ),
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def train_image_cnn_command(args: argparse.Namespace) -> int:
    values = cast(dict[str, Any], json.loads(args.config.read_text()))
    if values.pop("format", None) != "fly-brain-image-cnn-experiment-v1":
        raise ValueError("unsupported image CNN experiment config format")
    downsample_factor = int(values.pop("downsample_factor"))
    workers = int(values.pop("workers"))
    channel_widths = tuple(int(value) for value in values.pop("channel_widths"))
    kernel_sizes = tuple(int(value) for value in values.pop("kernel_sizes"))
    strides = tuple(int(value) for value in values.pop("strides"))
    include_directions = bool(values.pop("include_directions", False))
    steps = int(values.pop("steps"))
    batch_size = int(values.pop("batch_size"))
    learning_rate = float(values.pop("learning_rate"))
    seed = int(values.pop("seed"))
    if values:
        raise ValueError(f"unknown image CNN settings: {sorted(values)}")
    labels = CachedStillDataset.load(args.labels)
    batches = load_image_localization_batches(
        args.dataset,
        labels,
        downsample_factor=downsample_factor,
        workers=workers,
    )
    manifest = cast(dict[str, Any], json.loads((args.dataset / "dataset.json").read_text()))
    capture = cast(dict[str, Any], manifest["capture"])
    model = CNNLocalizationModel(
        image_height=int(capture["height"]) // downsample_factor,
        image_width=int(capture["width"]) // downsample_factor,
        channel_widths=channel_widths,
        kernel_sizes=kernel_sizes,
        strides=strides,
        include_directions=include_directions,
    )
    train, validation, test = (batches[name] for name in ("train", "validation", "test"))
    result = train_cnn(
        model,
        train,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
    )
    validation_prediction = model.predict_features(result.parameters, validation.features)
    threshold = select_presence_threshold(
        validation_prediction.presence_probability,
        validation.presence.astype(np.bool_),
        SpatialTrainingConfig(),
    )
    report: dict[str, object] = {
        "format": "fly-brain-image-cnn-report-v1",
        "git_revision": git_revision(),
        "dataset": labels.metadata,
        "model": {
            "kind": "raw_image_cnn",
            "input_shape": [model.image_height, model.image_width, 3],
            "channel_widths": list(channel_widths),
            "kernel_sizes": list(kernel_sizes),
            "strides": list(strides),
            "include_directions": include_directions,
            "trainable_parameters": model.trainable_parameter_count,
            "downsample_factor": downsample_factor,
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "samples": train.features.shape[0],
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "selected_presence_threshold": threshold,
        },
        "validation": asdict(
            evaluate_localization(
                validation_prediction, still_targets(validation), presence_threshold=threshold
            )
        ),
        "test": asdict(
            evaluate_localization(
                model.predict_features(result.parameters, test.features),
                still_targets(test),
                presence_threshold=threshold,
            )
        ),
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters.checkpoint_arrays(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def train_connectome_command(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    model_config, training_config = load_connectome_config(args.config)
    datasets = [CachedStillDataset.load(path) for path in args.caches]
    layout = cached_sensor_layout(datasets)
    graph, network, _, input_map, compiler = build_connectome(
        layout, args.connectome_root, model_config
    )
    input_manifest = input_map.to_manifest()
    input_payload = json.dumps(input_manifest, indent=2, sort_keys=True) + "\n"
    args.input_map.parent.mkdir(parents=True, exist_ok=True)
    args.input_map.write_text(input_payload)
    input_sha256 = hashlib.sha256(input_payload.encode()).hexdigest()
    plan = compiler.plan()
    model = ConnectomeLocalizationModel(compiler.compile(), model_config.settling_steps)
    frontend, frontend_manifest = connectome_frontend(
        model_config, args.frontend_checkpoint, datasets, input_map, training_config.batch_size
    )
    train = connectome_batch(datasets, "train", input_map, frontend)
    validation = connectome_batch(datasets, "validation", input_map, frontend)
    test = connectome_batch(datasets, "test", input_map, frontend)
    readout_statistics: dict[str, object] = {"mode": model_config.readout_normalization}
    if model_config.readout_normalization == "initial":
        sample = np.random.default_rng(training_config.seed).permutation(train.rows)[:2048]
        model = model.with_readout_normalization(
            model.initialize(training_config.seed),
            train.port_values[np.sort(sample)],
            batch_size=training_config.batch_size,
        )
        assert model.readout_scale is not None
        readout_statistics.update(
            {
                "samples": int(sample.size),
                "scale_min": float(np.min(model.readout_scale)),
                "scale_median": float(np.median(model.readout_scale)),
                "scale_max": float(np.max(model.readout_scale)),
            }
        )
    result = train_connectome(model, train, validation, training_config)
    # Fold any readout normalisation so the checkpoint holds plain parameters.
    result = result._replace(parameters=model.fold_readout_normalization(result.parameters))
    model = replace(model, readout_mean=None, readout_scale=None)
    validation_prediction = model.predict(
        result.parameters, validation, batch_size=training_config.batch_size
    )
    threshold = select_presence_threshold(
        validation_prediction.presence_probability,
        validation.presence.astype(np.bool_),
        training_config,
    )
    description = network.describe()
    report: dict[str, object] = {
        "format": "fly-brain-connectome-report-v1",
        "git_revision": git_revision(),
        "datasets": [dataset.metadata for dataset in datasets],
        "connectome": {
            "release_id": graph.release.release_id,
            "graph_sha256": graph.graph_sha256,
            "components": dict(description.component_sizes),
            "anatomical_synapse_count": description.anatomical_synapse_count,
            **network.component_summary(),
        },
        "input_map": {
            "path": str(args.input_map),
            "sha256": input_sha256,
            "method": input_map.method,
            "biological_status": input_map.biological_status.value,
            "source_width": input_map.source_width,
            "target_neuron_count": input_map.target_neuron_ids.size,
            "assignment_count": input_map.assignment_source_indices.size,
        },
        "frontend": frontend_manifest,
        "model": {
            **asdict(model_config),
            "compilation": asdict(plan),
            "readout_statistics": readout_statistics,
        },
        "training": {
            **asdict(training_config),
            "samples": train.rows,
            "completed_steps": len(result.losses),
            "best_step": result.best_step,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "validation_losses": [list(item) for item in result.validation_losses],
            "selected_presence_threshold": threshold,
        },
        "validation": asdict(
            evaluate_localization(
                validation_prediction,
                connectome_targets(validation),
                presence_threshold=threshold,
            )
        ),
        "test": evaluate_connectome(
            model, result.parameters, test, training_config.batch_size, threshold
        ),
        "per_dataset": {
            str(dataset.metadata["source_dataset_id"]): {
                split: evaluate_connectome(
                    model,
                    result.parameters,
                    connectome_batch([dataset], split, input_map, frontend),
                    training_config.batch_size,
                    threshold,
                )
                for split in ("validation", "test")
            }
            for dataset in datasets
        },
    }
    report["runtime"] = {
        "backend": jax.default_backend(),
        "devices": [str(device) for device in cast(list[Any], cast(Any, jax).devices())],
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def train_spatial_command(args: argparse.Namespace) -> int:
    model_config, training_config = load_spatial_config(args.config)
    datasets = [CachedStillDataset.load(path) for path in args.caches]
    train = spatial_batch(datasets, "train")
    validation = spatial_batch(datasets, "validation")
    test = spatial_batch(datasets, "test")
    lattice = default_lattice()
    if lattice.ommatidium_id.size != train.site_count:
        raise ValueError("cached sensor sites do not match the default fly-vision lattice")
    topology = build_angular_topology(
        train.directions,
        lattice.eye,
        neighbor_count=model_config.neighbor_count,
        radius_deg=model_config.neighbor_radius_deg,
    )
    model = SpatialLocalizationModel(train.channel_count, train.site_count, model_config)
    result = train_spatial(model, train, validation, topology, training_config)
    validation_prediction = model.predict(
        result.parameters, validation, topology, batch_size=training_config.batch_size
    )
    threshold = select_presence_threshold(
        validation_prediction.presence_probability,
        validation.presence.astype(np.bool_),
        training_config,
    )
    report: dict[str, object] = {
        "format": "fly-brain-spatial-report-v1",
        "git_revision": git_revision(),
        "datasets": [dataset.metadata for dataset in datasets],
        "model": {
            "kind": "spatial_coverage_localisation",
            "channel_count": model.channel_count,
            "site_count": model.site_count,
            **asdict(model_config),
        },
        "topology": {
            "valid_edges": int(np.count_nonzero(topology.neighbor_valid)),
            "possible_edges": int(topology.neighbor_valid.size),
        },
        "training": {
            **asdict(training_config),
            "samples": train.rows,
            "completed_steps": len(result.losses),
            "best_step": result.best_step,
            "initial_loss": result.losses[0],
            "final_loss": result.losses[-1],
            "validation_losses": [list(item) for item in result.validation_losses],
            "selected_presence_threshold": threshold,
        },
        "validation": asdict(
            evaluate_localization(
                validation_prediction,
                spatial_targets(validation),
                presence_threshold=threshold,
            )
        ),
        "test": evaluate_spatial(
            model, result.parameters, test, topology, training_config.batch_size, threshold
        ),
        "per_dataset": {
            str(dataset.metadata["source_dataset_id"]): {
                split: evaluate_spatial(
                    model,
                    result.parameters,
                    spatial_batch([dataset], split),
                    topology,
                    training_config.batch_size,
                    threshold,
                )
                for split in ("validation", "test")
            }
            for dataset in datasets
        },
    }
    report["checkpoint_manifest_sha256"] = save_checkpoint(
        args.checkpoint, result.parameters._asdict(), report
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0
