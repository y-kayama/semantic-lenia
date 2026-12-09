from __future__ import annotations

import numpy as np

from semantic_lenia_autonomous import (
    AV3Params,
    AutonomousSemanticLenia,
    Condition,
    block_features,
    initial_state,
    spectral_entropy,
)


SELECTED_PARAMS = AV3Params(
    size=32,
    channels=3,
    mu=0.17300517615672792,
    sigma=0.027859182573977948,
    dt=0.15238478440152015,
    radius=4,
    ring_center=0.3331881482226106,
    ring_width=0.147370416496886,
    beta=0.27782248418263406,
)


def full_burned_state(seed: int, burn_in: int = 512) -> np.ndarray:
    model = AutonomousSemanticLenia(SELECTED_PARAMS)
    state = initial_state(SELECTED_PARAMS, seed)
    for _ in range(burn_in):
        state = model.step(state, "full")
    return state


def collect_full_calibration(seed: int, steps: int = 1024, sample_every: int = 4) -> dict:
    model = AutonomousSemanticLenia(SELECTED_PARAMS)
    state = full_burned_state(seed)
    features = []
    masses = []
    for step_index in range(steps):
        state = model.step(state, "full")
        masses.append(float(state.mean()))
        if step_index % sample_every == 0:
            features.append(block_features(state))
    return {
        "seed": seed,
        "features": np.asarray(features, dtype=np.float64),
        "finite": bool(np.all(np.isfinite(state))),
        "range_min": float(state.min()),
        "range_max": float(state.max()),
        "mass_mean": float(np.mean(masses)),
    }


def fit_pca_ekg(calibration_records: list[dict], components: int = 8) -> dict:
    features = np.concatenate([record["features"] for record in calibration_records], axis=0)
    labels = np.concatenate(
        [np.full(record["features"].shape[0], record["seed"], dtype=np.int64) for record in calibration_records]
    )
    mean = features.mean(axis=0)
    centered = features - mean
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:components]
    scale = singular[:components] / np.sqrt(max(features.shape[0] - 1, 1))
    if np.any(scale <= 1e-12) or not np.all(np.isfinite(scale)):
        raise RuntimeError("PCA_EKG rank/scale failure")
    projections = (centered @ basis.T) / scale

    nearest = np.empty(projections.shape[0], dtype=np.float64)
    for seed in np.unique(labels):
        query_index = np.flatnonzero(labels == seed)
        reference_index = np.flatnonzero(labels != seed)
        delta = projections[query_index, None, :] - projections[None, reference_index, :]
        distances = np.sqrt(np.sum(delta * delta, axis=2))
        nearest[query_index] = distances.min(axis=1)
    tube_radius = float(np.quantile(nearest, 0.95))

    recurrence_distances = []
    for seed in np.unique(labels):
        trajectory = projections[labels == seed]
        for index in range(trajectory.shape[0]):
            if index + 17 >= trajectory.shape[0]:
                continue
            delta = trajectory[index + 17 :] - trajectory[index]
            recurrence_distances.append(np.sqrt(np.sum(delta * delta, axis=1)))
    pooled = np.concatenate(recurrence_distances)
    recurrence_threshold = float(np.quantile(pooled, 0.05))
    explained = singular * singular
    explained_ratio = explained[:components] / explained.sum()
    return {
        "mean": mean,
        "basis": basis,
        "scale": scale,
        "projections": projections,
        "labels": labels,
        "tube_radius": tube_radius,
        "recurrence_threshold": recurrence_threshold,
        "explained_variance_ratio": explained_ratio,
        "nearest_distances": nearest,
    }


def project(features: np.ndarray, calibration: dict) -> np.ndarray:
    return ((features - calibration["mean"]) @ calibration["basis"].T) / calibration["scale"]


def nearest_calibration_distance(projections: np.ndarray, calibration_points: np.ndarray) -> np.ndarray:
    output = np.empty(projections.shape[0], dtype=np.float64)
    chunk = 64
    for start in range(0, projections.shape[0], chunk):
        query = projections[start : start + chunk]
        delta = query[:, None, :] - calibration_points[None, :, :]
        output[start : start + chunk] = np.sqrt(np.sum(delta * delta, axis=2)).min(axis=1)
    return output


def recurrence_metrics(projections: np.ndarray, threshold: float, theiler: int = 16) -> dict:
    events = 0
    comparisons = 0
    minimum = np.inf
    for index in range(projections.shape[0]):
        if index + theiler + 1 >= projections.shape[0]:
            continue
        delta = projections[index + theiler + 1 :] - projections[index]
        distances = np.sqrt(np.sum(delta * delta, axis=1))
        events += int(np.count_nonzero(distances < threshold))
        comparisons += int(distances.size)
        minimum = min(minimum, float(distances.min()))
    return {
        "events": events,
        "comparisons": comparisons,
        "rate": float(events / comparisons) if comparisons else 0.0,
        "minimum": float(minimum) if np.isfinite(minimum) else None,
    }


def tube_lifetime(inside: np.ndarray, sample_every: int = 4, horizon: int = 2048) -> dict:
    outside_run = 0
    death_index = None
    reentry_index = None
    for index, value in enumerate(inside):
        if value:
            outside_run = 0
        else:
            outside_run += 1
            if death_index is None and outside_run == 5:
                death_index = index - 4
        if death_index is not None and index >= death_index + 3:
            if bool(np.all(inside[index - 2 : index + 1])):
                reentry_index = index - 2
                break
    lifetime = horizon if death_index is None else min(horizon, int((death_index + 1) * sample_every))
    return {
        "lifetime": lifetime,
        "death": death_index is not None,
        "death_sample": death_index,
        "reentry": reentry_index is not None,
        "reentry_sample": reentry_index,
    }


def run_confirmation_arm(
    initial: np.ndarray,
    seed: int,
    condition: Condition,
    calibration: dict,
    steps: int = 2048,
    sample_every: int = 4,
    perturbation_rms: float = 1e-7,
) -> tuple[dict, dict]:
    model = AutonomousSemanticLenia(SELECTED_PARAMS)
    state = initial.copy()
    rng = np.random.Generator(np.random.PCG64(seed + 900_000))
    direction = rng.normal(size=state.shape)
    direction /= np.sqrt(np.mean(direction * direction))
    partner = np.clip(state + perturbation_rms * direction, 0.0, 1.0)

    logs = []
    masses = []
    spatial_variances = []
    boundary_fractions = []
    features = []
    for step_index in range(steps):
        state_next = model.step(state, condition)
        partner_next = model.step(partner, condition)
        difference = partner_next - state_next
        distance = float(np.sqrt(np.mean(difference * difference)))
        if distance <= 1e-300 or not np.isfinite(distance):
            logs.append(float(np.log(1e-300 / perturbation_rms)))
            partner_next = state_next.copy()
        else:
            logs.append(float(np.log(distance / perturbation_rms)))
            partner_next = np.clip(state_next + difference * (perturbation_rms / distance), 0.0, 1.0)
        state, partner = state_next, partner_next
        masses.append(float(state.mean()))
        spatial_variances.append(float(np.mean(np.var(state, axis=(1, 2)))))
        boundary_fractions.append(float(np.mean((state < 1e-8) | (state > 1.0 - 1e-8))))
        if step_index % sample_every == 0:
            features.append(block_features(state))

    feature_matrix = np.asarray(features)
    projections = project(feature_matrix, calibration)
    nearest = nearest_calibration_distance(projections, calibration["projections"])
    inside = nearest <= calibration["tube_radius"]
    recurrence = recurrence_metrics(projections, calibration["recurrence_threshold"])
    life = tube_lifetime(inside, sample_every=sample_every, horizon=steps)
    near_periodic = False
    for lag in range(1, min(128, feature_matrix.shape[0] - 1) + 1):
        rms = np.sqrt(np.mean((feature_matrix[lag:] - feature_matrix[:-lag]) ** 2, axis=1))
        if np.any(rms < 1e-10):
            near_periodic = True
            break

    half = len(logs) // 2
    record = {
        "seed": seed,
        "condition": condition,
        "finite": bool(np.all(np.isfinite(state))),
        "range_min": float(state.min()),
        "range_max": float(state.max()),
        "mean_activity": float(np.mean(masses)),
        "mean_spatial_variance": float(np.mean(spatial_variances)),
        "mean_boundary_fraction": float(np.mean(boundary_fractions)),
        "lyapunov_per_step": float(np.mean(logs)),
        "lyapunov_first_half": float(np.mean(logs[:half])),
        "lyapunov_second_half": float(np.mean(logs[half:])),
        "spectral_entropy": spectral_entropy(np.asarray(masses)),
        "near_periodic": near_periodic,
        "tube_occupancy": float(np.mean(inside)),
        "nearest_tube_mean": float(np.mean(nearest)),
        "recurrence": recurrence,
        **life,
    }
    arrays = {
        "pca_ekg": projections.astype(np.float32),
        "nearest_tube_distance": nearest.astype(np.float32),
        "inside_tube": inside.astype(np.uint8),
        "mass": np.asarray(masses, dtype=np.float32),
    }
    return record, arrays


def bootstrap_interval(values: np.ndarray, seed: int = 312001, repetitions: int = 10_000) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    estimates = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        sample = values[rng.integers(0, values.size, size=values.size)]
        estimates[index] = float(np.mean(sample))
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def bootstrap_median_interval(values: np.ndarray, seed: int = 312002, repetitions: int = 10_000) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    estimates = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        sample = values[rng.integers(0, values.size, size=values.size)]
        estimates[index] = float(np.median(sample))
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]

