from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np


Condition = Literal["full", "attraction_only", "norm_matched_sham"]


SEMANTIC_ROLE_MATRIX = np.asarray(
    [
        [0.70, 0.20, 0.10],
        [0.20, 0.65, 0.15],
        [0.10, 0.15, 0.75],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class AV3Params:
    size: int = 32
    channels: int = 3
    radius: int = 7
    ring_center: float = 0.5
    ring_width: float = 0.15
    mu: float = 0.25
    sigma: float = 0.05
    dt: float = 0.1
    beta: float = 0.2

    def to_dict(self) -> dict:
        return asdict(self)


def validate_params(params: AV3Params) -> None:
    if params.size < 8 or params.channels != 3:
        raise ValueError("v3-A requires size>=8 and exactly 3 semantic channels")
    if not 1 <= params.radius < params.size / 2:
        raise ValueError("radius must be in [1, size/2)")
    if not 0.0 < params.ring_center < 1.0:
        raise ValueError("ring_center must be in (0,1)")
    if not 0.0 < params.ring_width < 1.0:
        raise ValueError("ring_width must be in (0,1)")
    if not 0.0 <= params.mu <= 1.0 or params.sigma <= 0.0:
        raise ValueError("invalid growth parameters")
    if not 0.0 < params.dt <= 1.0:
        raise ValueError("dt must be in (0,1]")
    if not 0.0 <= params.beta <= 1.0:
        raise ValueError("beta must be in [0,1]")


def semantic_coupling(beta: float) -> np.ndarray:
    matrix = (1.0 - beta) * np.eye(3, dtype=np.float64) + beta * SEMANTIC_ROLE_MATRIX
    if np.any(matrix < 0.0) or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-14):
        raise AssertionError("semantic coupling must be row-stochastic")
    return matrix


def ring_kernel(params: AV3Params) -> np.ndarray:
    validate_params(params)
    n = params.size
    coords = np.arange(n, dtype=np.float64)
    coords = np.minimum(coords, n - coords)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    scaled = rr / float(params.radius)
    kernel = np.exp(-0.5 * ((scaled - params.ring_center) / params.ring_width) ** 2)
    kernel[rr > params.radius] = 0.0
    total = float(kernel.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("degenerate kernel")
    return kernel / total


class AutonomousSemanticLenia:
    def __init__(self, params: AV3Params):
        validate_params(params)
        self.params = params
        self.kernel = ring_kernel(params)
        self.kernel_fft = np.fft.rfft2(self.kernel)
        self.coupling = semantic_coupling(params.beta)

    def potential(self, state: np.ndarray) -> np.ndarray:
        self._validate_state(state)
        convolved = np.empty_like(state, dtype=np.float64)
        for channel in range(self.params.channels):
            convolved[channel] = np.fft.irfft2(
                np.fft.rfft2(state[channel]) * self.kernel_fft,
                s=(self.params.size, self.params.size),
            ).real
        return np.einsum("cd,dxy->cxy", self.coupling, convolved, optimize=True)

    def growth_components(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        potential = self.potential(state)
        z = (potential - self.params.mu) / self.params.sigma
        signed = 2.0 * np.exp(-0.5 * z * z) - 1.0
        return np.maximum(signed, 0.0), np.minimum(signed, 0.0)

    def force(self, state: np.ndarray, condition: Condition) -> np.ndarray:
        positive, negative = self.growth_components(state)
        if condition == "full":
            return positive + negative
        if condition == "attraction_only":
            return positive
        if condition == "norm_matched_sham":
            rms = np.sqrt(np.mean(negative * negative, axis=(1, 2), keepdims=True))
            return positive - rms
        raise ValueError(f"unknown condition: {condition}")

    def step(self, state: np.ndarray, condition: Condition = "full") -> np.ndarray:
        force = self.force(state, condition)
        return np.clip(state + self.params.dt * force, 0.0, 1.0)

    def _validate_state(self, state: np.ndarray) -> None:
        expected = (self.params.channels, self.params.size, self.params.size)
        if state.shape != expected:
            raise ValueError(f"state shape {state.shape} != {expected}")
        if not np.all(np.isfinite(state)):
            raise ValueError("state is not finite")
        if np.any(state < 0.0) or np.any(state > 1.0):
            raise ValueError("state is outside [0,1]")


def initial_state(params: AV3Params, seed: int) -> np.ndarray:
    """Deterministic smooth random field; randomness is confined to t=0."""
    rng = np.random.Generator(np.random.PCG64(seed))
    raw = rng.random((params.channels, params.size, params.size), dtype=np.float64)
    smoother = AutonomousSemanticLenia(params)
    smooth = np.empty_like(raw)
    for channel in range(params.channels):
        smooth[channel] = np.fft.irfft2(
            np.fft.rfft2(raw[channel]) * smoother.kernel_fft,
            s=(params.size, params.size),
        ).real
    lo = smooth.min(axis=(1, 2), keepdims=True)
    hi = smooth.max(axis=(1, 2), keepdims=True)
    unit = (smooth - lo) / np.maximum(hi - lo, 1e-15)
    return 0.05 + 0.40 * unit


def block_features(state: np.ndarray, block: int = 4) -> np.ndarray:
    channels, height, width = state.shape
    if height % block or width % block:
        raise ValueError("block must divide spatial dimensions")
    reduced = state.reshape(channels, height // block, block, width // block, block).mean(axis=(2, 4))
    return reduced.reshape(-1)


def spectral_entropy(values: np.ndarray) -> float:
    centered = np.asarray(values, dtype=np.float64) - float(np.mean(values))
    power = np.abs(np.fft.rfft(centered)) ** 2
    if power.size <= 2 or float(power[1:].sum()) <= 0.0:
        return 0.0
    p = power[1:] / power[1:].sum()
    return float(-(p * np.log(p + 1e-300)).sum() / np.log(p.size))


def long_lag_recurrence(features: np.ndarray, threshold: float = 0.05, theiler: int = 16) -> dict:
    n = int(features.shape[0])
    events = 0
    comparisons = 0
    minimum = np.inf
    for i in range(n):
        if i + theiler + 1 >= n:
            continue
        delta = features[i + theiler + 1 :] - features[i]
        distances = np.sqrt(np.mean(delta * delta, axis=1))
        if distances.size:
            events += int(np.count_nonzero(distances < threshold))
            comparisons += int(distances.size)
            minimum = min(minimum, float(distances.min()))
    return {
        "events": events,
        "comparisons": comparisons,
        "rate": float(events / comparisons) if comparisons else 0.0,
        "minimum_rms": float(minimum) if np.isfinite(minimum) else None,
    }


def evaluate_trajectory(
    params: AV3Params,
    seed: int,
    condition: Condition = "full",
    burn_in: int = 256,
    steps: int = 768,
    sample_every: int = 4,
    perturbation_rms: float = 1e-7,
) -> dict:
    model = AutonomousSemanticLenia(params)
    state = initial_state(params, seed)
    for _ in range(burn_in):
        state = model.step(state, condition)

    rng = np.random.Generator(np.random.PCG64(seed + 900_000))
    direction = rng.normal(size=state.shape)
    direction /= np.sqrt(np.mean(direction * direction))
    partner = np.clip(state + perturbation_rms * direction, 0.0, 1.0)

    log_growth: list[float] = []
    masses: list[float] = []
    spatial_variances: list[float] = []
    boundary_fractions: list[float] = []
    sampled_features: list[np.ndarray] = []
    near_periodic = False
    recent_states: list[np.ndarray] = []

    for step_index in range(steps):
        state_next = model.step(state, condition)
        partner_next = model.step(partner, condition)
        difference = partner_next - state_next
        distance = float(np.sqrt(np.mean(difference * difference)))
        if distance <= 1e-300 or not np.isfinite(distance):
            log_growth.append(float(np.log(1e-300 / perturbation_rms)))
            partner_next = state_next.copy()
        else:
            log_growth.append(float(np.log(distance / perturbation_rms)))
            partner_next = np.clip(state_next + difference * (perturbation_rms / distance), 0.0, 1.0)

        state = state_next
        partner = partner_next
        masses.append(float(state.mean()))
        spatial_variances.append(float(np.mean(np.var(state, axis=(1, 2)))))
        boundary_fractions.append(float(np.mean((state < 1e-8) | (state > 1.0 - 1e-8))))

        if step_index % sample_every == 0:
            sampled_features.append(block_features(state))

        if step_index >= steps - 128:
            for prior in recent_states:
                if float(np.sqrt(np.mean((state - prior) ** 2))) < 1e-10:
                    near_periodic = True
                    break
            recent_states.append(state.copy())
            if len(recent_states) > 128:
                recent_states.pop(0)

    feature_matrix = np.asarray(sampled_features)
    recurrence = long_lag_recurrence(feature_matrix)
    return {
        "seed": seed,
        "condition": condition,
        "params": params.to_dict(),
        "finite": bool(np.all(np.isfinite(state))),
        "range_min": float(state.min()),
        "range_max": float(state.max()),
        "mean_activity": float(np.mean(masses)),
        "temporal_mass_std": float(np.std(masses)),
        "mean_spatial_variance": float(np.mean(spatial_variances)),
        "mean_boundary_fraction": float(np.mean(boundary_fractions)),
        "lyapunov_per_step": float(np.mean(log_growth)),
        "spectral_entropy": spectral_entropy(np.asarray(masses)),
        "long_lag_recurrence": recurrence,
        "near_periodic": near_periodic,
        "steps": steps,
        "burn_in": burn_in,
        "sample_every": sample_every,
    }

