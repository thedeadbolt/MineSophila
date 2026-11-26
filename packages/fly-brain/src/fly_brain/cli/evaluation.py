"""Scoring helpers shared by the training commands."""

from dataclasses import asdict

import numpy as np

from fly_brain.connectome import (
    BrainParameters,
)
from fly_brain.contracts import BrainTargets
from fly_brain.datasets import (
    CachedClipDataset,
)
from fly_brain.models import (
    ActionPrediction,
    ActionTemporalBatch,
    ConnectomeBatch,
    ConnectomeLocalizationModel,
    ConnectomeTrainingConfig,
    LocalizationBatch,
    MLPLocalizationModel,
    MLPParameters,
    SpatialBatch,
    SpatialLocalizationModel,
    SpatialParameters,
    SpatialTopology,
    SpatialTrainingConfig,
    TemporalBatch,
    TemporalPrediction,
)
from fly_brain.tasks import HoneyLocalizationPrediction, evaluate_localization


def evaluate_actions(prediction: ActionPrediction, batch: ActionTemporalBatch) -> dict[str, object]:
    predicted = prediction.values[batch.action_mask]
    expected = batch.actions[batch.action_mask]
    error = predicted - expected
    return {
        "sample_count": int(predicted.shape[0]),
        "mean_absolute_error": np.mean(np.abs(error), axis=0).tolist(),
        "root_mean_square_error": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
    }


def static_temporal_prediction(batch: TemporalBatch) -> TemporalPrediction:
    if batch.input_width < 4:
        raise ValueError("temporal cache lacks the four spatial frontend features")
    directions = batch.features[:, :, 1:4]
    norms = np.linalg.norm(directions, axis=2, keepdims=True)
    directions = np.divide(
        directions,
        np.maximum(norms, 1e-6),
        out=np.zeros_like(directions),
    )
    return TemporalPrediction(batch.features[:, :, 0], directions, batch.time_mask)


def select_temporal_threshold(prediction: TemporalPrediction, batch: TemporalBatch) -> float:
    mask = batch.time_mask
    probabilities = prediction.presence_probability[mask]
    truth = batch.presence[mask] > 0.5
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        predicted = probabilities >= threshold
        positive = truth
        negative = ~truth
        recall = float(np.mean(predicted[positive])) if positive.any() else 0.0
        specificity = float(np.mean(~predicted[negative])) if negative.any() else 0.0
        score = (recall + specificity) / 2.0
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def split_scenes(dataset: CachedClipDataset, split: str) -> list[str]:
    """The scene of each batch row of ``split``, in batch order."""
    return [
        scene
        for scene, name in zip(dataset.scene_ids, dataset.splits, strict=True)
        if name == split
    ]


def evaluate_temporal(
    prediction: TemporalPrediction,
    batch: TemporalBatch,
    threshold: float,
    interval_mask: np.ndarray | None = None,
) -> dict[str, object] | None:
    mask = batch.time_mask if interval_mask is None else batch.time_mask & interval_mask
    if not mask.any():
        return None
    flat_prediction = HoneyLocalizationPrediction(
        prediction.presence_probability.reshape(-1),
        prediction.direction.reshape(-1, 3),
    )
    targets = BrainTargets(
        time_mask=mask.reshape(-1),
        honey_present=(batch.presence > 0.5).reshape(-1),
        honey_direction=batch.direction.reshape(-1, 3),
    )
    return asdict(evaluate_localization(flat_prediction, targets, presence_threshold=threshold))


def temporal_diagnostics(
    prediction: TemporalPrediction,
    batch: TemporalBatch,
    visible: np.ndarray,
) -> dict[str, object]:
    consecutive = (
        batch.time_mask[:, 1:] & batch.time_mask[:, :-1] & visible[:, 1:] & visible[:, :-1]
    )
    predicted_change = _angular_change(prediction.direction[:, :-1], prediction.direction[:, 1:])
    target_change = _angular_change(batch.direction[:, :-1], batch.direction[:, 1:])
    stability_error = (
        float(np.mean(np.abs(predicted_change[consecutive] - target_change[consecutive])))
        if consecutive.any()
        else None
    )
    recovery_errors: list[list[float]] = [[] for _ in range(5)]
    recovery_count = 0
    for row in range(batch.sequences):
        transitions = (
            np.flatnonzero(
                batch.time_mask[row, 1:]
                & visible[row, 1:]
                & ~visible[row, :-1]
                & (batch.presence[row, 1:] > 0.5)
            )
            + 1
        )
        recovery_count += int(transitions.size)
        for start in transitions:
            for horizon in range(5):
                index = start + horizon
                if index >= batch.time_steps or not batch.time_mask[row, index]:
                    break
                error = _angular_change(
                    prediction.direction[row, index][None, :],
                    batch.direction[row, index][None, :],
                )[0]
                if np.isfinite(error):
                    recovery_errors[horizon].append(float(error))
    return {
        "visible_motion_stability_error_deg": stability_error,
        "recovery_event_count": recovery_count,
        "recovery_bearing_error_deg": [
            float(np.mean(values)) if values else None for values in recovery_errors
        ],
    }


def _angular_change(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_norm = np.linalg.norm(first, axis=-1)
    second_norm = np.linalg.norm(second, axis=-1)
    usable = (first_norm > 1e-6) & (second_norm > 1e-6)
    result = np.full(first_norm.shape, np.nan, dtype=np.float32)
    cosine = np.sum(first * second, axis=-1) / np.maximum(first_norm * second_norm, 1e-12)
    result[usable] = np.degrees(np.arccos(np.clip(cosine[usable], -1.0, 1.0)))
    return result


def still_targets(batch: LocalizationBatch) -> BrainTargets:
    return BrainTargets(
        time_mask=batch.time_mask,
        honey_present=batch.presence.astype(np.bool_),
        honey_direction=batch.direction,
    )


def connectome_targets(batch: ConnectomeBatch) -> BrainTargets:
    return BrainTargets(
        time_mask=np.ones(batch.rows, dtype=np.bool_),
        honey_present=batch.presence.astype(np.bool_),
        honey_direction=batch.direction,
    )


def evaluate_connectome(
    model: ConnectomeLocalizationModel,
    parameters: BrainParameters,
    batch: ConnectomeBatch,
    batch_size: int,
    threshold: float,
) -> dict[str, object]:
    return asdict(
        evaluate_localization(
            model.predict(parameters, batch, batch_size=batch_size),
            connectome_targets(batch),
            presence_threshold=threshold,
        )
    )


def spatial_targets(batch: SpatialBatch) -> BrainTargets:
    weighted = batch.coverage @ batch.directions
    norms = np.linalg.norm(weighted, axis=1)
    direction = np.zeros_like(weighted, dtype=np.float32)
    nonzero = norms > 0
    direction[nonzero] = weighted[nonzero] / norms[nonzero, None]
    return BrainTargets(
        time_mask=np.ones(batch.rows, dtype=np.bool_),
        honey_present=batch.presence.astype(np.bool_),
        honey_direction=direction,
        honey_coverage=batch.coverage,
    )


def select_presence_threshold(
    probabilities: np.ndarray,
    truth: np.ndarray,
    config: SpatialTrainingConfig | ConnectomeTrainingConfig,
) -> float:
    thresholds = np.linspace(
        config.threshold_search_min,
        config.threshold_search_max,
        config.threshold_search_steps,
    )
    positive = truth
    negative = ~truth
    best_threshold = float(thresholds[0])
    best_score = -1.0
    for threshold in thresholds:
        predicted = probabilities >= threshold
        recall = float(np.mean(predicted[positive])) if positive.any() else 0.0
        specificity = float(np.mean(~predicted[negative])) if negative.any() else 0.0
        score = (recall + specificity) / 2.0
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def evaluate_spatial(
    model: SpatialLocalizationModel,
    parameters: SpatialParameters,
    batch: SpatialBatch,
    topology: SpatialTopology,
    batch_size: int,
    threshold: float,
) -> dict[str, object]:
    return asdict(
        evaluate_localization(
            model.predict(parameters, batch, topology, batch_size=batch_size),
            spatial_targets(batch),
            presence_threshold=threshold,
        )
    )


def evaluate_mlp(
    model: MLPLocalizationModel, parameters: MLPParameters, batch: LocalizationBatch
) -> dict[str, object]:
    return asdict(
        evaluate_localization(
            model.predict_features(parameters, batch.features),
            still_targets(batch),
        )
    )
